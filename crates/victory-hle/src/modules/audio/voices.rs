//! Names the voice that makes noise: `VICTORY_AUDIO_VOICES=<seconds>` keeps a
//! meter on what each source of audio of ours hands to the title (the XMA
//! output rings, the Opus decoder's output, the DSP's input and output) and,
//! at the end of every window of that many seconds (1 by default for `1`),
//! logs a warning for each source whose window had samples that are not
//! numbers, samples past full scale, jumps between neighbouring samples, or
//! the roughness of noise. The title mixes in software, so what the speakers
//! get is its mix of these; a source that is already garbage here is the
//! one to look at, and a mix that is garbage while every source is clean
//! (the DSP's input is the title's own mix) is the title's or the host's.
//!
//! Counting costs a pass over the samples handed over, only while the switch
//! is on; without it no meter is made.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The most lines logged in a second, over all sources: a noisy mix must not
/// become a flood of lines.
const LINES_PER_SECOND: u32 = 8;

/// A jump between neighbouring samples of this share of full scale is a
/// click (the figure of the click counts of the recordings: 16000 / 32768).
pub const JUMP: f32 = 0.488;

/// Past this share of full scale a sample counts as clipped.
pub const CLIP: f32 = 0.9985;

/// Mean absolute difference between neighbours over mean absolute sample:
/// about 1.4 for white noise, 0.1 to 0.4 for music and speech.
pub const ROUGH: f32 = 0.9;

/// Below this mean absolute sample (-60 dBFS) a window is too quiet for its
/// roughness to say anything.
const QUIET: f32 = 0.001;

/// Windows shorter than this many samples do not say anything either.
const MIN_SAMPLES: u64 = 256;

/// The window length from `VICTORY_AUDIO_VOICES` (seconds; unset, 0 or text
/// that is not a number: off).
pub fn window(text: Option<&str>) -> Option<Duration> {
    text.and_then(|t| t.trim().parse::<u32>().ok())
        .filter(|&s| s > 0)
        .map(|s| Duration::from_secs(u64::from(s.min(60))))
}

/// The window of this process, read once.
pub fn configured() -> Option<Duration> {
    static WINDOW: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| window(std::env::var("VICTORY_AUDIO_VOICES").ok().as_deref()))
}

/// Where a meter sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// An XMA context's output ring (16-bit PCM).
    Xma,
    /// An Opus stream's output (floats).
    Opus,
    /// What the title hands to a DSP stream (floats): its own mix.
    DspIn,
    /// What a DSP stream gives back (floats).
    DspOut,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Xma => "xma",
            Kind::Opus => "opus",
            Kind::DspIn => "dsp-in",
            Kind::DspOut => "dsp-out",
        }
    }
}

/// What one window of one source held.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    pub samples: u64,
    /// Largest absolute sample, share of full scale.
    pub peak: f32,
    /// Mean absolute sample.
    pub mean: f32,
    /// Mean absolute difference of neighbours over `mean`.
    pub rough: f32,
    pub jumps: u64,
    pub clipped: u64,
    pub non_finite: u64,
    /// Floats that are not zero and not normal (a fade's tail).
    pub denormals: u64,
}

impl Report {
    /// What is wrong with the window, if anything.
    pub fn problem(&self) -> Option<&'static str> {
        if self.non_finite > 0 {
            Some("samples that are not numbers")
        } else if self.clipped > 0 {
            Some("samples at or past full scale")
        } else if self.samples >= MIN_SAMPLES && self.mean >= QUIET && self.rough >= ROUGH {
            Some("noise (rough)")
        } else if self.jumps >= 3 {
            Some("jumps between neighbouring samples")
        } else {
            None
        }
    }
}

/// Counts the samples of one source, one window at a time.
#[derive(Debug)]
pub struct Meter {
    pub kind: Kind,
    /// A number that names the source in the log (the XMA context, the Opus
    /// stream, the DSP stream).
    pub id: u32,
    pub channels: usize,
    pub rate: u32,
    since: Instant,
    samples: u64,
    peak: f32,
    sum: f64,
    diff: f64,
    jumps: u64,
    clipped: u64,
    non_finite: u64,
    denormals: u64,
    /// The last sample of each channel, for the difference with the next.
    last: [Option<f32>; 2],
}

impl Meter {
    pub fn new(kind: Kind, id: u32, channels: usize, rate: u32, now: Instant) -> Meter {
        Meter {
            kind,
            id,
            channels: channels.clamp(1, 2),
            rate,
            since: now,
            samples: 0,
            peak: 0.0,
            sum: 0.0,
            diff: 0.0,
            jumps: 0,
            clipped: 0,
            non_finite: 0,
            denormals: 0,
            last: [None; 2],
        }
    }

    /// 16-bit samples, interleaved by the meter's channels.
    pub fn push_i16(&mut self, samples: &[i16]) {
        for (i, &s) in samples.iter().enumerate() {
            self.sample(i % self.channels, f32::from(s) / 32768.0);
        }
    }

    /// Float samples, interleaved by the meter's channels.
    pub fn push_f32(&mut self, samples: &[f32]) {
        for (i, &s) in samples.iter().enumerate() {
            self.sample(i % self.channels, s);
        }
    }

    fn sample(&mut self, channel: usize, s: f32) {
        self.samples += 1;
        if !s.is_finite() {
            self.non_finite += 1;
            // The next difference is with a number again.
            self.last[channel] = None;
            return;
        }
        if s != 0.0 && !s.is_normal() {
            self.denormals += 1;
        }
        let a = s.abs();
        self.peak = self.peak.max(a);
        self.sum += f64::from(a);
        self.clipped += u64::from(a >= CLIP);
        if let Some(before) = self.last[channel] {
            let d = (s - before).abs();
            self.diff += f64::from(d);
            self.jumps += u64::from(d >= JUMP);
        }
        self.last[channel] = Some(s);
    }

    /// The window is over at `now` (at least `window` since it began).
    pub fn due(&self, now: Instant, window: Duration) -> bool {
        now.saturating_duration_since(self.since) >= window
    }

    /// Ends the window: what it held, and a new one begins at `now`.
    pub fn take(&mut self, now: Instant) -> Report {
        let mean = if self.samples > 0 {
            (self.sum / self.samples as f64) as f32
        } else {
            0.0
        };
        let rough = if self.sum > 0.0 {
            (self.diff / self.sum) as f32
        } else {
            0.0
        };
        let report = Report {
            samples: self.samples,
            peak: self.peak,
            mean,
            rough,
            jumps: self.jumps,
            clipped: self.clipped,
            non_finite: self.non_finite,
            denormals: self.denormals,
        };
        self.since = now;
        self.samples = 0;
        self.peak = 0.0;
        self.sum = 0.0;
        self.diff = 0.0;
        self.jumps = 0;
        self.clipped = 0;
        self.non_finite = 0;
        self.denormals = 0;
        // `last` is kept: a stream cut into windows has no jump at the cut.
        report
    }

    /// At the end of a window, logs the source if the window held a problem
    /// (at most [`LINES_PER_SECOND`] lines a second over all sources).
    pub fn check(&mut self, now: Instant, window: Duration) {
        if !self.due(now, window) {
            return;
        }
        let report = self.take(now);
        let Some(problem) = report.problem() else {
            return;
        };
        if !allow(now) {
            return;
        }
        tracing::warn!(
            source = self.kind.name(),
            id = self.id,
            channels = self.channels,
            rate = self.rate,
            problem,
            samples = report.samples,
            peak = format_args!("{:.3}", report.peak),
            mean_dbfs = format_args!("{:.1}", dbfs(report.mean)),
            rough = format_args!("{:.2}", report.rough),
            jumps = report.jumps,
            clipped = report.clipped,
            non_finite = report.non_finite,
            denormals = report.denormals,
            "audio voice: suspect output"
        );
    }
}

fn dbfs(level: f32) -> f32 {
    20.0 * level.max(1e-9).log10()
}

/// Rations the lines of all sources.
#[derive(Debug, Default)]
pub struct Limiter {
    second: Option<Instant>,
    lines: u32,
}

impl Limiter {
    /// Whether a line may be logged at `now`.
    pub fn allow(&mut self, now: Instant) -> bool {
        match self.second {
            Some(at) if now.saturating_duration_since(at) < Duration::from_secs(1) => {}
            _ => {
                self.second = Some(now);
                self.lines = 0;
            }
        }
        self.lines += 1;
        self.lines <= LINES_PER_SECOND
    }
}

fn allow(now: Instant) -> bool {
    static LIMITER: Mutex<Limiter> = Mutex::new(Limiter {
        second: None,
        lines: 0,
    });
    LIMITER.lock().unwrap_or_else(|e| e.into_inner()).allow(now)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter(channels: usize) -> Meter {
        Meter::new(Kind::Xma, 7, channels, 48_000, Instant::now())
    }

    /// A xorshift noise in -1..1, the same each run.
    fn noise(n: usize, mut seed: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f32 / (1u64 << 52) as f32 - 1.0
            })
            .collect()
    }

    fn tone(n: usize, hz: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (std::f32::consts::TAU * hz * i as f32 / 48_000.0).sin())
            .collect()
    }

    #[test]
    fn the_switch_is_seconds() {
        assert_eq!(window(None), None);
        assert_eq!(window(Some("0")), None);
        assert_eq!(window(Some("soon")), None);
        assert_eq!(window(Some("1")), Some(Duration::from_secs(1)));
        assert_eq!(window(Some(" 5 ")), Some(Duration::from_secs(5)));
        assert_eq!(window(Some("9999")), Some(Duration::from_secs(60)));
    }

    #[test]
    fn a_clean_tone_has_no_problem() {
        let mut m = meter(1);
        m.push_f32(&tone(48_000, 440.0, 0.5));
        let r = m.take(Instant::now());
        assert_eq!(r.samples, 48_000);
        assert!((r.peak - 0.5).abs() < 0.01, "{r:?}");
        assert!(r.rough < 0.1, "{r:?}");
        assert_eq!(r.problem(), None, "{r:?}");
        assert_eq!(
            (r.jumps, r.clipped, r.non_finite, r.denormals),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn white_noise_is_rough_and_names_itself() {
        let mut m = meter(2);
        m.push_f32(&noise(9_600, 42).iter().map(|x| x * 0.1).collect::<Vec<_>>());
        let r = m.take(Instant::now());
        assert!(r.rough > 1.2, "{r:?}");
        assert_eq!(r.problem(), Some("noise (rough)"));
    }

    #[test]
    fn noise_under_minus_60_dbfs_is_not_judged() {
        let mut m = meter(1);
        m.push_f32(
            &noise(4_800, 3)
                .iter()
                .map(|x| x * 0.0005)
                .collect::<Vec<_>>(),
        );
        let r = m.take(Instant::now());
        assert!(r.mean < QUIET, "{r:?}");
        assert_eq!(r.problem(), None);
    }

    #[test]
    fn a_step_is_a_jump_and_three_make_a_problem() {
        let mut m = meter(1);
        // A square wave of 0.4 and -0.4 swings 0.8 at each edge.
        let mut wave = vec![0.0f32; 1000];
        for (i, s) in wave.iter_mut().enumerate() {
            *s = if (i / 100) % 2 == 0 { 0.4 } else { -0.4 };
        }
        m.push_f32(&wave);
        let r = m.take(Instant::now());
        assert_eq!(r.jumps, 9);
        assert_eq!(r.problem(), Some("jumps between neighbouring samples"));
    }

    #[test]
    fn channels_are_not_neighbours() {
        // Left at +0.6, right at -0.6, steady: no jump between frames'
        // channels, which interleaving puts side by side.
        let mut m = meter(2);
        let frames: Vec<f32> = (0..2000)
            .map(|i| if i % 2 == 0 { 0.6 } else { -0.6 })
            .collect();
        m.push_f32(&frames);
        let r = m.take(Instant::now());
        assert_eq!(r.jumps, 0, "{r:?}");
        assert_eq!(r.problem(), None, "{r:?}");
    }

    #[test]
    fn numbers_that_are_not_numbers_are_counted_and_do_not_poison_the_rest() {
        let mut m = meter(1);
        let mut x = tone(1000, 200.0, 0.3);
        x[10] = f32::NAN;
        x[20] = f32::INFINITY;
        x[30] = f32::NEG_INFINITY;
        m.push_f32(&x);
        let r = m.take(Instant::now());
        assert_eq!(r.non_finite, 3);
        assert!(
            r.peak.is_finite() && r.mean.is_finite() && r.rough.is_finite(),
            "{r:?}"
        );
        assert_eq!(r.problem(), Some("samples that are not numbers"));
        // The window after is clean and starts empty.
        m.push_f32(&tone(1000, 200.0, 0.3));
        let r = m.take(Instant::now());
        assert_eq!((r.non_finite, r.samples), (0, 1000));
    }

    #[test]
    fn full_scale_and_denormals_are_counted() {
        let mut m = meter(1);
        let mut x = vec![0.0f32; 100];
        x[3] = 1.0;
        x[4] = -1.5;
        x[50] = 1e-40;
        m.push_f32(&x);
        let r = m.take(Instant::now());
        assert_eq!(r.clipped, 2);
        assert_eq!(r.denormals, 1);
        assert_eq!(r.problem(), Some("samples at or past full scale"));
    }

    #[test]
    fn sixteen_bit_samples_are_judged_as_their_share_of_full_scale() {
        let mut m = meter(2);
        let mut x = vec![0i16; 600];
        x[100] = 32_767;
        x[101] = 0;
        m.push_i16(&x);
        let r = m.take(Instant::now());
        assert_eq!(r.clipped, 1);
        assert!((r.peak - 32_767.0 / 32_768.0).abs() < 1e-6);
        // Garbage in the whole range is noise and jumps.
        let mut m = meter(1);
        let garbage: Vec<i16> = noise(4_800, 9)
            .iter()
            .map(|x| (x * 20_000.0) as i16)
            .collect();
        m.push_i16(&garbage);
        let r = m.take(Instant::now());
        assert!(r.jumps > 100 && r.rough > 1.0, "{r:?}");
    }

    #[test]
    fn a_window_is_due_after_its_length() {
        let t0 = Instant::now();
        let m = Meter::new(Kind::Opus, 1, 1, 48_000, t0);
        let w = Duration::from_secs(1);
        assert!(!m.due(t0 + Duration::from_millis(999), w));
        assert!(m.due(t0 + w, w));
    }

    #[test]
    fn lines_are_rationed_per_second() {
        let mut l = Limiter::default();
        let t0 = Instant::now();
        let allowed = (0..20).filter(|_| l.allow(t0)).count();
        assert_eq!(allowed as u32, LINES_PER_SECOND);
        assert!(l.allow(t0 + Duration::from_millis(1001)));
    }

    #[test]
    fn the_report_of_synthetic_voices_names_the_offender() {
        // Three sources, one of them noise: only it has a problem.
        let t0 = Instant::now();
        let mut voices: Vec<Meter> = (0..3)
            .map(|id| Meter::new(Kind::Xma, id, 1, 48_000, t0))
            .collect();
        voices[0].push_f32(&tone(4_800, 300.0, 0.3));
        voices[1].push_f32(&noise(4_800, 77).iter().map(|x| x * 0.4).collect::<Vec<_>>());
        voices[2].push_f32(&tone(4_800, 1200.0, 0.2));
        let problems: Vec<(u32, Option<&str>)> = voices
            .iter_mut()
            .map(|m| (m.id, m.take(t0 + Duration::from_secs(1)).problem()))
            .collect();
        assert_eq!(problems[0], (0, None));
        assert_eq!(problems[1].0, 1);
        assert!(problems[1].1.is_some());
        assert_eq!(problems[2], (2, None));
    }
}

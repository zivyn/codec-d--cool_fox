//! What the screen got, and when: the displayed-frame stamps (`VICTORY_PRESENT_STAMPS`).
//!
//! Every number the fork had about frame generation was a RENDERED frame time (the title's present interval, the host's
//! present call). With frame generation the screen gets two frames for each one rendered, put on the swap chain by
//! Streamline's pacer, and the player feels how evenly THOSE come, not the rendered rate. Streamline's own guide says
//! the interval between present calls is not a measure of it. Nothing of ours saw the displayed frames until this.
//!
//! Two kinds of stamps, both in the performance counter's ticks:
//!
//! - `h`: our host's present call of a rendered frame (the call, its return, the frames the pacer said it showed for it);
//! - `d`: a change of the swap chain's frame statistics (`IDXGISwapChain::GetFrameStatistics`: the present count, the
//!   refresh counts and the time of the vertical blank the last flip was shown at), seen by a thread of ours that asks
//!   every millisecond. A change is one frame put on the screen, real or generated, whichever made it (both go through
//!   the same swap chain). The tick at which the thread saw it is good to about a millisecond; the sync time is the
//!   display's own, a multiple of the refresh on a fixed refresh rate.
//!
//! `VICTORY_PRESENT_STAMPS=1` logs one summary line every 5 s; `=<path>` also writes `<path>` (comma separated, the
//! first lines start with `#`; read it with `bin\pace-read.py`). Off: one relaxed load a present, no thread.
//!
//! The pure part (the spread of a series of gaps, the short-then-long count, the change test) has the tests.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS, IDXGISwapChain3};

/// What a series of gaps (milliseconds) looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spread {
    pub n: usize,
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    /// Standard deviation over the mean (0 for one gap).
    pub cv: f64,
}

/// The spread of `gaps`; `None` for none. Percentiles by nearest rank on a sorted copy.
pub(crate) fn spread(gaps: &[f64]) -> Option<Spread> {
    if gaps.is_empty() {
        return None;
    }
    let mut sorted = gaps.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let rank = |p: f64| sorted[(((p / 100.0) * n as f64).ceil() as usize).clamp(1, n) - 1];
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let var = sorted.iter().map(|g| (g - mean) * (g - mean)).sum::<f64>() / n as f64;
    Some(Spread {
        n,
        mean,
        p50: rank(50.0),
        p95: rank(95.0),
        p99: rank(99.0),
        max: sorted[n - 1],
        cv: if mean > 0.0 { var.sqrt() / mean } else { 0.0 },
    })
}

/// How many times a gap under `short` is followed by one over `long`: two frames close together, then a hole.
pub(crate) fn short_then_long(gaps: &[f64], short: f64, long: f64) -> usize {
    gaps.windows(2)
        .filter(|w| w[0] < short && w[1] > long)
        .count()
}

/// The gaps, in milliseconds, between consecutive stamps (ticks of `freq` a second). A stamp that does not come
/// after the one before it (a clock quirk) is skipped.
pub(crate) fn gaps_ms(stamps: &[u64], freq: u64) -> Vec<f64> {
    stamps
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| (w[1] - w[0]) as f64 * 1000.0 / freq.max(1) as f64)
        .collect()
}

/// What `GetFrameStatistics` said: the fields a flip is told by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Flip {
    pub present_count: u32,
    pub present_refresh: u32,
    pub sync_refresh: u32,
    pub sync_qpc: i64,
}

impl Flip {
    fn of(s: &DXGI_FRAME_STATISTICS) -> Flip {
        Flip {
            present_count: s.PresentCount,
            present_refresh: s.PresentRefreshCount,
            sync_refresh: s.SyncRefreshCount,
            sync_qpc: s.SyncQPCTime,
        }
    }
}

/// Whether `now` is another frame on the screen than `last` (the first answer is).
pub(crate) fn is_new(last: Option<Flip>, now: Flip) -> bool {
    last != Some(now)
}

/// A displayed frame the thread saw.
#[derive(Clone, Copy)]
struct Seen {
    at: u64,
    flip: Flip,
}

/// A rendered frame's present call.
#[derive(Clone, Copy)]
struct Host {
    frame: u64,
    call: u64,
    ret: u64,
    shown: u32,
}

/// `VICTORY_PRESENT_STAMPS`: off (`None`), or on with the path of the file (`Some(None)` for the log line alone).
fn asked() -> Option<Option<PathBuf>> {
    static ASKED: OnceLock<Option<Option<PathBuf>>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let v = std::env::var("VICTORY_PRESENT_STAMPS").ok()?;
            let v = v.trim();
            match v {
                "" | "0" => None,
                "1" => Some(None),
                path => Some(Some(PathBuf::from(path))),
            }
        })
        .clone()
}

static ON: AtomicBool = AtomicBool::new(false);

/// Whether the stamps are on in this run.
pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

static FREQ: OnceLock<u64> = OnceLock::new();

fn freq() -> u64 {
    *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        (f as u64).max(1)
    })
}

fn qpc() -> u64 {
    let mut c = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut c) };
    c as u64
}

/// The performance counter now, for a present call's stamp; 0 with the stamps off.
pub(crate) fn mark() -> u64 {
    if on() { qpc() } else { 0 }
}

/// The rendered frame `frame`'s present call began at `called` and returned at `returned` ([`mark`]); the pacer said
/// it showed `shown` frames for it. Costs one lock and one push; nothing with the stamps off.
pub(crate) fn host_present(frame: u64, called: u64, returned: u64, shown: u32) {
    if !on() || called == 0 {
        return;
    }
    let mut hosts = SHARED.hosts.lock().unwrap_or_else(|e| e.into_inner());
    // (The thread drains it every millisecond; this keeps a run whose thread died from growing.)
    if hosts.len() < 4096 {
        hosts.push(Host {
            frame,
            call: called,
            ret: returned,
            shown,
        });
    }
}

/// The swap chain, for the thread.
struct Chain(IDXGISwapChain3);

// SAFETY: DXGI's swap chain is free-threaded (its calls take its own lock); the thread only asks for statistics.
unsafe impl Send for Chain {}

struct Shared {
    swap_chain: Mutex<Option<Chain>>,
    hosts: Mutex<Vec<Host>>,
}

static SHARED: Shared = Shared {
    swap_chain: Mutex::new(None),
    hosts: Mutex::new(Vec::new()),
};

/// The swap chain the frames are shown by was made: the stamps' thread asks it for its statistics. Starts the thread
/// the first time. Nothing with the stamps off.
pub(crate) fn attach(swap_chain: &IDXGISwapChain3) {
    let Some(path) = asked() else { return };
    *SHARED.swap_chain.lock().unwrap_or_else(|e| e.into_inner()) = Some(Chain(swap_chain.clone()));
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        ON.store(true, Relaxed);
        let spawned = std::thread::Builder::new().name("victory-pace".into()).spawn(move || run(path));
        match spawned {
            Ok(_) => tracing::info!("present stamps on (VICTORY_PRESENT_STAMPS): the swap chain's frame statistics are asked every millisecond; a summary line every 5 s"),
            Err(e) => {
                ON.store(false, Relaxed);
                tracing::warn!(error = %e, "present stamps: the thread did not start");
            }
        }
    });
}

/// The swap chain is let go (its owner drops it): the thread holds no reference past this.
pub(crate) fn detach() {
    *SHARED.swap_chain.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The window of a summary line: what was seen since the last.
#[derive(Default)]
struct Window {
    seen: Vec<Seen>,
    hosts: Vec<Host>,
    errors: u64,
    first_error: Option<i32>,
    jumps: u64,
}

fn run(path: Option<PathBuf>) {
    use std::io::Write;
    let freq = freq();
    let base = qpc();
    let mut file = path.and_then(|p| match std::fs::File::create(&p) {
        Ok(f) => {
            let mut w = std::io::BufWriter::new(f);
            let epoch_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
            let _ = writeln!(w, "# victory present stamps v1: qpc_freq={freq} base_qpc={base} base_epoch_ms={epoch_ms}");
            let _ = writeln!(w, "# h,frame,call_us,ret_us,shown   d,seen_us,present_count,present_refresh,sync_refresh,sync_us (microseconds since base)");
            Some(w)
        }
        Err(e) => {
            tracing::warn!(error = %e, path = %p.display(), "present stamps: the file was not made");
            None
        }
    });
    let us = |t: u64| (t.saturating_sub(base)) as u128 * 1_000_000 / freq as u128;
    let mut last: Option<Flip> = None;
    let mut window = Window::default();
    let mut window_began = std::time::Instant::now();
    let mut scratch: Vec<Host> = Vec::new();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1));
        {
            let guard = SHARED.swap_chain.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Chain(swap_chain)) = guard.as_ref() {
                let mut stats = DXGI_FRAME_STATISTICS::default();
                // SAFETY: a live swap chain and a structure to fill.
                let got = unsafe { swap_chain.GetFrameStatistics(&mut stats) };
                let at = qpc();
                match got {
                    Ok(()) => {
                        let now = Flip::of(&stats);
                        if is_new(last, now) {
                            if let Some(l) = last {
                                if now.present_count.wrapping_sub(l.present_count) > 1 {
                                    window.jumps += 1;
                                }
                            }
                            last = Some(now);
                            window.seen.push(Seen { at, flip: now });
                            if let Some(w) = file.as_mut() {
                                let _ = writeln!(
                                    w,
                                    "d,{},{},{},{},{}",
                                    us(at),
                                    now.present_count,
                                    now.present_refresh,
                                    now.sync_refresh,
                                    us(now.sync_qpc.max(0) as u64)
                                );
                            }
                        }
                    }
                    Err(e) => {
                        window.errors += 1;
                        window.first_error.get_or_insert(e.code().0);
                    }
                }
            }
        }
        scratch.clear();
        scratch.append(&mut SHARED.hosts.lock().unwrap_or_else(|e| e.into_inner()));
        for h in &scratch {
            if let Some(w) = file.as_mut() {
                let _ = writeln!(w, "h,{},{},{},{}", h.frame, us(h.call), us(h.ret), h.shown);
            }
        }
        window.hosts.extend_from_slice(&scratch);
        if window_began.elapsed() >= std::time::Duration::from_secs(5) {
            summary(&window, freq, window_began.elapsed().as_secs_f64());
            if let Some(w) = file.as_mut() {
                let _ = w.flush();
            }
            window = Window::default();
            window_began = std::time::Instant::now();
        }
    }
}

fn say(label: &str, s: Option<Spread>, short_long: Option<usize>) -> String {
    match s {
        None => format!("{label}: none"),
        Some(s) => format!(
            "{label}: {} gaps, mean {:.1} p50 {:.1} p95 {:.1} p99 {:.1} max {:.1} ms, CV {:.2}{}",
            s.n,
            s.mean,
            s.p50,
            s.p95,
            s.p99,
            s.max,
            s.cv,
            short_long.map_or(String::new(), |c| format!(
                ", {c} under 20 ms then over 70 ms"
            )),
        ),
    }
}

fn summary(window: &Window, freq: u64, secs: f64) {
    let seen_at: Vec<u64> = window.seen.iter().map(|s| s.at).collect();
    let by_poll = gaps_ms(&seen_at, freq);
    // (The display's own time: the same vertical blank twice is one gap of 0, left out.)
    let mut sync: Vec<u64> = window
        .seen
        .iter()
        .map(|s| s.flip.sync_qpc.max(0) as u64)
        .collect();
    sync.dedup();
    let by_sync = gaps_ms(&sync, freq);
    let calls: Vec<u64> = window.hosts.iter().map(|h| h.call).collect();
    let rendered = gaps_ms(&calls, freq);
    let shown: u64 = window.hosts.iter().map(|h| u64::from(h.shown)).sum();
    let in_call: f64 = window
        .hosts
        .iter()
        .map(|h| (h.ret.saturating_sub(h.call)) as f64 * 1000.0 / freq as f64)
        .sum::<f64>()
        / window.hosts.len().max(1) as f64;
    tracing::info!(
        "displayed frames, last {:.1} s (VICTORY_PRESENT_STAMPS): {} flips seen ({:.1} a second; the present count jumped by more than 1 between asks {} times; {} asks failed{}), {} rendered presents (the pacer said {} frames for them; the present call took {:.2} ms); {}; {}; {}",
        secs,
        window.seen.len(),
        window.seen.len() as f64 / secs.max(0.001),
        window.jumps,
        window.errors,
        window
            .first_error
            .map_or(String::new(), |c| format!(", first {:#x}", c as u32)),
        window.hosts.len(),
        shown,
        in_call,
        say(
            "displayed, by when the thread saw them",
            spread(&by_poll),
            Some(short_then_long(&by_poll, 20.0, 70.0))
        ),
        say(
            "displayed, by the display's sync time",
            spread(&by_sync),
            Some(short_then_long(&by_sync, 20.0, 70.0))
        ),
        say(
            "rendered, present call to present call",
            spread(&rendered),
            None
        ),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_of_even_gaps_has_no_variation() {
        let s = spread(&[45.0; 20]).unwrap();
        assert_eq!(
            (s.n, s.mean, s.p50, s.p99, s.max),
            (20, 45.0, 45.0, 45.0, 45.0)
        );
        assert!(s.cv.abs() < 1e-12);
    }

    #[test]
    fn spread_ranks_and_cv() {
        // 1..=100: nearest rank, mean 50.5.
        let gaps: Vec<f64> = (1..=100).map(f64::from).collect();
        let s = spread(&gaps).unwrap();
        assert_eq!((s.p50, s.p95, s.p99, s.max), (50.0, 95.0, 99.0, 100.0));
        assert!((s.mean - 50.5).abs() < 1e-9);
        assert!((s.cv - 28.866_070_047_722_12 / 50.5).abs() < 1e-9);
        assert_eq!(spread(&[]), None);
        let one = spread(&[7.0]).unwrap();
        assert_eq!((one.p50, one.p99, one.cv), (7.0, 7.0, 0.0));
    }

    #[test]
    fn a_generated_frame_next_to_a_real_one_is_counted() {
        // Pairs of 10 and 80 ms: the real frame, a generated one 10 ms behind it, then a hole.
        let gaps = [
            10.0, 80.0, 10.0, 80.0, 45.0, 45.0, 19.9, 70.1, 20.0, 90.0, 70.0,
        ];
        // 10 then 80, 10 then 80, 19.9 then 70.1: three. (20.0 is not under 20; 70.0 is not over 70.)
        assert_eq!(short_then_long(&gaps, 20.0, 70.0), 3);
        assert_eq!(short_then_long(&[45.0; 10], 20.0, 70.0), 0);
        assert_eq!(short_then_long(&[], 20.0, 70.0), 0);
        assert_eq!(short_then_long(&[10.0], 20.0, 70.0), 0);
    }

    #[test]
    fn gaps_are_in_milliseconds_and_skip_a_clock_that_stands_still_or_goes_back() {
        // 10 MHz: 450,000 ticks are 45 ms.
        let g = gaps_ms(
            &[0, 450_000, 900_000, 900_000, 1_350_000, 1_300_000],
            10_000_000,
        );
        assert_eq!(g.len(), 3);
        assert!(g.iter().all(|x| (x - 45.0).abs() < 1e-9));
    }

    #[test]
    fn a_flip_is_new_when_any_field_moves() {
        let a = Flip {
            present_count: 10,
            present_refresh: 100,
            sync_refresh: 100,
            sync_qpc: 5,
        };
        assert!(is_new(None, a));
        assert!(!is_new(Some(a), a));
        assert!(is_new(
            Some(a),
            Flip {
                present_count: 11,
                ..a
            }
        ));
        assert!(is_new(
            Some(a),
            Flip {
                sync_refresh: 101,
                ..a
            }
        ));
        assert!(is_new(Some(a), Flip { sync_qpc: 6, ..a }));
        assert!(is_new(
            Some(a),
            Flip {
                present_refresh: 101,
                ..a
            }
        ));
    }

    #[test]
    fn off_costs_nothing() {
        // No variable in a test run: no stamp, nothing kept.
        assert_eq!(mark(), 0);
        host_present(1, 0, 0, 2);
        assert!(SHARED.hosts.lock().unwrap().is_empty());
    }
}

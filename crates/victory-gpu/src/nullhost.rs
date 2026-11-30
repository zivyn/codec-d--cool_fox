//! The null-host floor (`VICTORY_NULL_HOST=1|2`): a TIMING-ONLY mode, off by default. THE PICTURE IS
//! WRONG, the title's data written by the card never arrives, and the title may stop or crash.
//!
//! The question (ARCH3, M3): how fast does the title go on this CPU if the host's work is free? If
//! its own frame, with the driver, is above ~45 ms, a 33 ms period does not exist here; if it is
//! below ~30 ms, it does and the rest is ours to cut.
//!
//! What it takes away, by level:
//! - `1`: the lists of the title translate to nothing (`crate::list::thin`): no draw, dispatch, copy,
//!   barrier, clear, state or pipeline of the title reaches the host (its bottom-of-pipe writes
//!   do, so the memory the title polls for its own fences is still written). The lane, the card and the
//!   landing run, with nothing to carry: what is left is the lane's per-submission overhead and
//!   the present. Frame pacing stays as it is. Read the usual lines.
//! - `2`: as `1` (the writes too), and the title's queue calls do not enter the host at all: a
//!   submission is dropped, a `Signal` sets its fence at once, a `Wait` waits for nothing, and the
//!   present is a counter; the frame clock does not hold the title back either (`..._PACED=1`
//!   keeps it). No lane thread works. The line below is the only one of the frame: the process
//!   CPU per frame and the time between the title's presents.
//!
//! What stays, because the title makes the calls: its list recording (the words it writes down),
//! the descriptor mirror, the resource and heap calls, the write guards its memory writes meet,
//! the title's own threads and the driver's.
//!
//! Risks. The title polls memory the card was to write (the `1` keeps its fence writes, `2` does
//! not: a spin on a value that never comes); reads back what the card made (occlusion, culling,
//! feedback, timestamps), which is stale or zero; waits for a texture to be streamed in through the
//! lists. The `1` is the safer; the `2` may hang the title, in which case the line stops and
//! `1` is the answer.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The level asked for (0: off).
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| parse(std::env::var("VICTORY_NULL_HOST").ok().as_deref()))
}

fn parse(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Whether the title's lists translate to (almost) nothing.
pub(crate) fn lists() -> bool {
    level() >= 1
}

/// Whether the title's queue calls stay out of the host.
pub(crate) fn queue() -> bool {
    level() >= 2
}

/// Whether the frame clock lets the title run free (level 2, unless `VICTORY_NULL_HOST_PACED=1`).
pub(crate) fn unpaced() -> bool {
    static PACED: OnceLock<bool> = OnceLock::new();
    queue()
        && !*PACED
            .get_or_init(|| std::env::var_os("VICTORY_NULL_HOST_PACED").is_some_and(|v| v == "1"))
}

/// Whether the translation of a title's call `op` is left out at `level`: all of them but a list's
/// end and its reset, and at level 1 the two bottom-of-pipe writes.
pub(crate) fn skips(level: u8, op: u64, keep: &[u64]) -> bool {
    level != 0 && !keep.contains(&op)
}

pub(crate) const EXECUTES: usize = 0;
pub(crate) const SIGNALS: usize = 1;
pub(crate) const WAITS: usize = 2;
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn count(which: usize) {
    COUNTS[which].fetch_add(1, Ordering::Relaxed);
}

/// The window of the line: since when, the last present, the gaps between presents (microseconds),
/// and the process times at its start.
struct Window {
    began: Instant,
    last: Option<Instant>,
    gaps: Vec<u32>,
    cpu: (f64, f64),
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// The title's present at level 2 (nothing else of it runs); every 5 s one line.
pub(crate) fn present(frame: u64) {
    let now = Instant::now();
    let mut guard = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let window = guard.get_or_insert_with(|| {
        tracing::warn!(
            "VICTORY_NULL_HOST=2: TIMING ONLY. The host takes no submission, sets every fence at once and shows nothing; the picture is wrong and the title may stop. It runs {}",
            if unpaced() { "unpaced" } else { "paced by the frame clock" }
        );
        Window { began: now, last: None, gaps: Vec::new(), cpu: process_ms() }
    });
    if let Some(last) = window.last {
        window.gaps.push(
            now.duration_since(last)
                .as_micros()
                .min(u128::from(u32::MAX)) as u32,
        );
    }
    window.last = Some(now);
    if now.duration_since(window.began) < Duration::from_secs(5) {
        return;
    }
    let seconds = now.duration_since(window.began).as_secs_f64();
    let frames = window.gaps.len().max(1) as f64;
    let (user, kernel) = process_ms();
    let (p50, p95, max) = quantiles(&mut window.gaps);
    let n = |which: usize| COUNTS[which].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "null host (VICTORY_NULL_HOST=2, timing only), per title frame over {seconds:.1} s: {:.2} ms between presents (median {:.2}, 95th {:.2}, longest {:.1}) = {:.1} frames a second; the process ran {:.1} ms user + {:.1} ms kernel; {:.1} submissions dropped, {:.1} signals set at once, {:.1} waits skipped; title frame {frame}",
        seconds * 1000.0 / frames,
        p50,
        p95,
        max,
        frames / seconds,
        (user - window.cpu.0) / frames,
        (kernel - window.cpu.1) / frames,
        n(EXECUTES),
        n(SIGNALS),
        n(WAITS),
    );
    window.began = now;
    window.gaps.clear();
    window.cpu = (user, kernel);
}

/// The median, the 95th percentile and the longest of `gaps` (microseconds), in milliseconds;
/// `gaps` ends up sorted.
fn quantiles(gaps: &mut [u32]) -> (f64, f64, f64) {
    if gaps.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    gaps.sort_unstable();
    let at = |q: f64| f64::from(gaps[((gaps.len() - 1) as f64 * q).round() as usize]) / 1000.0;
    (at(0.5), at(0.95), at(1.0))
}

/// The process's user and kernel time so far, in milliseconds.
fn process_ms() -> (f64, f64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: plain out parameters of the right type.
    let done = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    let ms = |t: FILETIME| {
        ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 10_000.0
    };
    if done == 0 {
        (0.0, 0.0)
    } else {
        (ms(user), ms(kernel))
    }
}

/// Once, at the first present of any level: says what is on.
pub(crate) fn announce() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if level() == 1 {
        ONCE.call_once(|| {
            tracing::warn!(
                "VICTORY_NULL_HOST=1: TIMING ONLY. The title's lists translate to nothing (its bottom-of-pipe writes aside); the picture is wrong"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_is_read_from_one_or_two_only() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("1")), 1);
        assert_eq!(parse(Some(" 2 ")), 2);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("3")), 0);
        assert_eq!(parse(Some("")), 0);
    }

    #[test]
    fn a_level_leaves_out_every_call_but_the_ones_kept() {
        let keep = [7, 9];
        assert!(!skips(0, 1, &keep), "off: nothing is left out");
        assert!(skips(1, 1, &keep));
        assert!(!skips(1, 7, &keep));
        assert!(skips(2, 1, &[]), "level 2 keeps what the caller says");
    }

    #[test]
    fn the_quantiles_are_of_the_gaps_in_milliseconds() {
        let mut gaps: Vec<u32> = (1..=100).map(|i| i * 1000).collect();
        gaps.reverse();
        let (p50, p95, max) = quantiles(&mut gaps);
        assert_eq!((p50, max), (51.0, 100.0));
        assert_eq!(p95, 95.0);
        assert_eq!(quantiles(&mut []), (0.0, 0.0, 0.0));
    }

    #[test]
    fn the_process_has_run_some() {
        let (user, kernel) = process_ms();
        assert!(user + kernel > 0.0);
    }
}

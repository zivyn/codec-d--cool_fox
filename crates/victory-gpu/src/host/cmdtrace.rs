//! Diagnostics: the card's time of every command of the title, in the order the commands ran, written to a file
//! (`VICTORY_PERFCMD=<file>` with `VICTORY_GPU_TIMING=1`, the diagnostics exe; `docs/switches.md`).
//!
//! `VICTORY_GPU_TIMING` puts a timestamp on the card in front of each noted command and sums the time by what the
//! command ran (a pipeline, a kind), which shows the heaviest programs and nothing of the order. The commands of the
//! title are 9,000 small ones a frame, and what a fuser or a cheaper kind of call can save depends on what lies next to
//! what: which dispatches of one program follow one another with nothing between, and what the card does after each of
//! the title's waits. The file has one row for each noted command: the frame, the submission, the list in it, the
//! queue kind, the command's place in the list, the microseconds from its stamp to the next one's, and its note (the
//! kind and size first, the pipeline in brackets, the stage hashes after a bar).
//!
//! What a row's time covers: from the stamp in front of the command to the stamp in front of the next noted command or
//! the end of the list. A command is noted when it is recorded, after its own binding and its argument clamp, so the
//! time of a row is the command itself plus whatever was recorded after it and before the next note: the host's
//! state setting for the next command, which is part of the per-command floor. Waits and the passes that clamp
//! indirect arguments are noted as commands of their own (`wait ...`, `clamp ...`), so the time after a wait is the
//! row of the wait: the drain of everything before it, which the stamp in front of it waited for, is in the row
//! before. A timestamp waits for what came before it: a timed run is serial, so what the card overlaps untimed is
//! counted twice here (the number is an upper bound, as every timed run's), and every row carries one stamp's own
//! cost, which `perfcmd-read.py` takes from the shortest rows.
//!
//! One window is written: the frames from the first list after `VICTORY_PERFCMD_SKIP_S` seconds, as many as
//! `VICTORY_PERFCMD_FRAMES` (4 by default). A list that holds more notes than a list has stamps is cut there: the
//! rows of the list say so by ending at the number of stamps.

// (Without diagnostics nothing calls it; the pure parts have tests that run in every build.)
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The longest note of a row, in characters.
const NOTE_CHARS: usize = 240;

/// Rows written in all, the most (a window of frames is some 12,000 rows a frame: this stops a window left open).
const MOST_ROWS: u64 = 600_000;

/// The file `VICTORY_PERFCMD` names, if it is set.
fn path() -> Option<&'static std::ffi::OsString> {
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var_os("VICTORY_PERFCMD").filter(|v| !v.is_empty()))
        .as_ref()
}

/// Whether the trace is on: the file is named and this is the diagnostics exe.
pub(crate) fn on() -> bool {
    cfg!(feature = "diagnostics") && path().is_some()
}

/// A number the variable `name` holds, or `default`.
fn number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Seconds to leave out, and frames to write.
fn window() -> (u64, u64) {
    static WINDOW: OnceLock<(u64, u64)> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        (
            number("VICTORY_PERFCMD_SKIP_S", 0),
            number("VICTORY_PERFCMD_FRAMES", 4).max(1),
        )
    })
}

/// The name of a title queue kind in a row (the kinds of `copystat`).
fn queue_name(kind: u32) -> &'static str {
    match kind {
        0 => "graphics",
        1 => "copy",
        2 => "compute",
        _ => "unknown",
    }
}

/// One row of the file, without its line end. A command's note may hold anything the title's names and values
/// were made of: tabs and line ends are spaces, and the note is cut to [`NOTE_CHARS`] characters.
pub(crate) fn row(
    frame: u64,
    submission: u64,
    place: usize,
    queue: u32,
    index: usize,
    ms: f64,
    note: &str,
) -> String {
    let note: String = note
        .chars()
        .take(NOTE_CHARS)
        .map(|c| {
            if c == '\t' || c == '\n' || c == '\r' {
                ' '
            } else {
                c
            }
        })
        .collect();
    format!(
        "{frame}\t{submission}\t{place}\t{}\t{index}\t{:.3}\t{note}",
        queue_name(queue),
        ms * 1e3
    )
}

/// The columns of the file's first line.
pub(crate) const HEADER: &str = "frame\tsubmission\tlist\tqueue\tindex\tus\tnote";

struct Sink {
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// The frame of the first list written.
    first: Option<u64>,
    rows: u64,
    done: bool,
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// The seconds since the trace was first asked about.
static STARTED: OnceLock<Instant> = OnceLock::new();

/// The window's frames written so far are over, or the rows ran out.
static CLOSED: AtomicU64 = AtomicU64::new(0);

/// The commands of one list that ran, in order, as `(milliseconds, note)` (`HostList::ordered`), in `frame`'s
/// submission `submission`, the list's `place` in it, on a queue of kind `queue`.
pub(crate) fn list(
    frame: u64,
    submission: u64,
    place: usize,
    queue: u32,
    commands: &[(f64, String)],
) {
    let Some(path) = path() else {
        return;
    };
    let started = STARTED.get_or_init(Instant::now);
    let (skip_s, frames) = window();
    if CLOSED.load(Relaxed) != 0 || started.elapsed().as_secs() < skip_s {
        return;
    }
    let mut guard = SINK.lock().unwrap_or_else(|e| e.into_inner());
    let sink = guard.get_or_insert_with(|| {
        let out = match std::fs::File::create(path) {
            Ok(file) => Some(std::io::BufWriter::new(file)),
            Err(e) => {
                tracing::warn!(error = %e, "the file of VICTORY_PERFCMD could not be made");
                None
            }
        };
        Sink {
            out,
            first: None,
            rows: 0,
            done: false,
        }
    });
    let Some(out) = sink.out.as_mut() else {
        return;
    };
    if sink.done {
        return;
    }
    let first = *sink.first.get_or_insert(frame);
    if frame >= first + frames || sink.rows >= MOST_ROWS {
        sink.done = true;
        CLOSED.store(1, Relaxed);
        let _ = out.flush();
        tracing::info!(
            rows = sink.rows,
            frames,
            "the commands' trace is written (VICTORY_PERFCMD)"
        );
        return;
    }
    if sink.rows == 0 {
        let _ = writeln!(out, "{HEADER}");
    }
    for (index, (ms, note)) in commands.iter().enumerate() {
        let _ = writeln!(
            out,
            "{}",
            row(frame, submission, place, queue, index, *ms, note)
        );
    }
    sink.rows += commands.len() as u64;
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_has_the_columns_of_the_header_and_microseconds() {
        let r = row(
            7,
            41,
            3,
            0,
            12,
            0.00425,
            "dispatch 8x1x1 g 1x1x1 [compute aa] | bb: u4=0x1",
        );
        let cols: Vec<&str> = r.split('\t').collect();
        assert_eq!(cols.len(), HEADER.split('\t').count());
        assert_eq!(&cols[..6], ["7", "41", "3", "graphics", "12", "4.250"]);
        assert!(cols[6].starts_with("dispatch 8x1x1 g 1x1x1 [compute aa]"));
    }

    #[test]
    fn a_note_with_tabs_and_line_ends_stays_one_cell_and_is_cut() {
        let long = format!("copy\tto\nsomewhere\r{}", "x".repeat(1000));
        let r = row(0, 0, 0, 2, 0, 0.0, &long);
        let cols: Vec<&str> = r.split('\t').collect();
        assert_eq!(cols.len(), 7);
        assert_eq!(cols[3], "compute");
        assert_eq!(cols[6].chars().count(), NOTE_CHARS);
        assert!(!r.contains('\n') && !r.contains('\r'));
        assert!(cols[6].starts_with("copy to somewhere "));
    }

    #[test]
    fn a_queue_of_no_known_kind_is_named_unknown() {
        assert_eq!(queue_name(u32::MAX), "unknown");
        assert_eq!(queue_name(1), "copy");
    }
}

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
//! One window is written: the frames from the first list after `VICTORY_PERFCMD_SKIP_S` seconds that hold at least
//! `VICTORY_PERFCMD_MIN` commands (4,000: a world frame has some 10,000; the menus and the loading have fewer), as many
//! as `VICTORY_PERFCMD_FRAMES` (4 by default). A frame is written when the next one begins. A list that holds more
//! notes than a list has stamps is cut there: the rows of the list say so by ending at the number of stamps.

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

/// Seconds to leave out, frames to write, and the commands a frame must hold to be one of the title's.
fn window() -> (u64, u64, u64) {
    static WINDOW: OnceLock<(u64, u64, u64)> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        (
            number("VICTORY_PERFCMD_SKIP_S", 0),
            number("VICTORY_PERFCMD_FRAMES", 4).max(1),
            number("VICTORY_PERFCMD_MIN", 4000),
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
    out: Option<Box<dyn Write + Send>>,
    /// Frames written so far, and rows.
    kept: u64,
    rows: u64,
    /// The rows of the frame being recorded, until the frame is over and its size is known.
    frame: u64,
    pending: Vec<String>,
    done: bool,
}

impl Sink {
    /// The frame in `pending` is over: written if it is a world's frame (as many rows as `least`), else dropped.
    fn end_frame(&mut self, least: usize, frames: u64) {
        let rows = std::mem::take(&mut self.pending);
        let Some(out) = self.out.as_mut() else {
            return;
        };
        if rows.len() < least {
            return;
        }
        if self.rows == 0 {
            let _ = writeln!(out, "{HEADER}");
        }
        for row in &rows {
            let _ = writeln!(out, "{row}");
        }
        let _ = out.flush();
        self.rows += rows.len() as u64;
        self.kept += 1;
        if self.kept >= frames || self.rows >= MOST_ROWS {
            self.done = true;
            CLOSED.store(1, Relaxed);
            tracing::info!(
                rows = self.rows,
                frames = self.kept,
                "the commands' trace is written (VICTORY_PERFCMD)"
            );
        }
    }
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// The seconds since the trace was first asked about.
static STARTED: OnceLock<Instant> = OnceLock::new();

/// The window's frames are written, or the rows ran out.
static CLOSED: AtomicU64 = AtomicU64::new(0);

/// The commands of one list that ran, in order, as `(milliseconds, note)` (`HostList::ordered`), in `frame`'s
/// submission `submission`, the list's `place` in it, on a queue of kind `queue`. A frame is written when the next
/// one begins, and only if it holds `VICTORY_PERFCMD_MIN` commands: the frames of the menus and the loading are not
/// the title's.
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
    let (skip_s, frames, least) = window();
    if CLOSED.load(Relaxed) != 0 || started.elapsed().as_secs() < skip_s {
        return;
    }
    let mut guard = SINK.lock().unwrap_or_else(|e| e.into_inner());
    let sink = guard.get_or_insert_with(|| {
        let out = match std::fs::File::create(path) {
            Ok(file) => Some(Box::new(std::io::BufWriter::new(file)) as Box<dyn Write + Send>),
            Err(e) => {
                tracing::warn!(error = %e, "the file of VICTORY_PERFCMD could not be made");
                None
            }
        };
        Sink {
            out,
            kept: 0,
            rows: 0,
            frame,
            pending: Vec::new(),
            done: false,
        }
    });
    if sink.done || sink.out.is_none() {
        return;
    }
    if sink.frame != frame {
        sink.end_frame(least as usize, frames);
        sink.frame = frame;
        if sink.done {
            return;
        }
    }
    for (index, (ms, note)) in commands.iter().enumerate() {
        sink.pending
            .push(row(frame, submission, place, queue, index, *ms, note));
    }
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

    /// A writer the test can read back.
    #[derive(Clone, Default)]
    struct Shared(std::sync::Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn sink(out: &Shared) -> Sink {
        Sink {
            out: Some(Box::new(out.clone())),
            kept: 0,
            rows: 0,
            frame: 0,
            pending: Vec::new(),
            done: false,
        }
    }

    #[test]
    fn a_small_frame_is_dropped_and_a_big_one_written_with_the_header_once() {
        let out = Shared::default();
        let mut s = sink(&out);
        s.pending = vec!["menu".to_owned(); 3];
        s.end_frame(5, 2);
        assert!(out.0.lock().unwrap().is_empty() && s.kept == 0 && s.pending.is_empty());
        for n in 0..2 {
            s.pending = (0..5).map(|i| format!("row {n} {i}")).collect();
            s.end_frame(5, 3);
        }
        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1 + 10);
        assert_eq!(lines[0], HEADER);
        assert_eq!(lines[1], "row 0 0");
        assert_eq!(lines[10], "row 1 4");
        assert_eq!((s.kept, s.rows, s.done), (2, 10, false));
    }

    #[test]
    fn the_window_closes_after_the_frames_asked_for() {
        let out = Shared::default();
        let mut s = sink(&out);
        for _ in 0..2 {
            s.pending = vec!["x".to_owned(); 4];
            s.end_frame(4, 2);
        }
        assert!(s.done && s.kept == 2);
        // (a closed window is the caller's to honour: `list` returns before it feeds a done sink)
        assert_eq!(CLOSED.load(Relaxed), 1);
    }
}

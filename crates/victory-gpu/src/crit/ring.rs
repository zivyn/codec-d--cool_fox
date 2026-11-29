//! The buffers of the trace and what is made of them: a ring of frame records written by every thread with single atomic
//! operations, a ring of events, and the collector that closes frames, writes the files and keeps the rows of the
//! summary. Nothing here reads a clock or the process: the caller gives the moments, so it is tested on its own.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::math::{self, Row, f::*};
use super::path::{self, Path};

/// One frame's record: its number (0: not open) and its fields.
pub(super) struct Slot {
    tag: AtomicU64,
    v: [AtomicU64; NF],
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            tag: AtomicU64::new(0),
            v: [const { AtomicU64::new(0) }; NF],
        }
    }
}

/// The records of the last `N` frames: frame `n` is in place `n % N`, and a stamp for it is kept only while the place is open
/// for it ([`Slots::open`]), so a stamp for a frame long gone, or not yet opened, is dropped.
pub(super) struct Slots<const N: usize>([Slot; N]);

impl<const N: usize> Slots<N> {
    pub(super) const fn new() -> Self {
        Slots([const { Slot::new() }; N])
    }

    fn place(&self, n: u64) -> &Slot {
        &self.0[(n % N as u64) as usize]
    }

    fn get(&self, n: u64) -> Option<&Slot> {
        let s = self.place(n);
        (s.tag.load(Ordering::Acquire) == n).then_some(s)
    }

    /// Opens the place of frame `n`, empty (what was in it is gone).
    pub(super) fn open(&self, n: u64) {
        let s = self.place(n);
        s.tag.store(0, Ordering::Release);
        for x in &s.v {
            x.store(0, Ordering::Relaxed);
        }
        s.tag.store(n, Ordering::Release);
    }

    /// Whether frame `n` has its place.
    #[cfg(test)]
    pub(super) fn is_open(&self, n: u64) -> bool {
        self.get(n).is_some()
    }

    /// Sets field `i` of frame `n` to `x`.
    pub(super) fn put(&self, n: u64, i: usize, x: u64) {
        if let Some(s) = self.get(n) {
            s.v[i].store(x, Ordering::Relaxed);
        }
    }

    /// Sets field `i` of frame `n` if nothing was set (the first of several).
    pub(super) fn first(&self, n: u64, i: usize, x: u64) {
        if let Some(s) = self.get(n) {
            let _ = s.v[i].compare_exchange(0, x, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// Raises field `i` of frame `n` to `x` (the last of several moments, the longest of several spans).
    pub(super) fn last(&self, n: u64, i: usize, x: u64) {
        if let Some(s) = self.get(n) {
            s.v[i].fetch_max(x, Ordering::Relaxed);
        }
    }

    /// Adds `x` to field `i` of frame `n`.
    pub(super) fn add(&self, n: u64, i: usize, x: u64) {
        if let Some(s) = self.get(n) {
            s.v[i].fetch_add(x, Ordering::Relaxed);
        }
    }

    /// The record of frame `n`, if its place is still its.
    pub(super) fn read(&self, n: u64) -> Option<[u64; NF]> {
        let s = self.get(n)?;
        let mut out = [0u64; NF];
        for (o, x) in out.iter_mut().zip(&s.v) {
            *o = x.load(Ordering::Relaxed);
        }
        (s.tag.load(Ordering::Acquire) == n).then_some(out)
    }
}

/// One event: what, when, of which frame, and what the kind says in `a`, `b`, `c`.
struct Ev {
    /// The event's sequence number plus one, shifted left by 8, with its kind in the low byte (0: empty or being written).
    sk: AtomicU64,
    t: AtomicU64,
    frame: AtomicU64,
    a: AtomicU64,
    b: AtomicU64,
    c: AtomicU64,
}

impl Ev {
    const fn new() -> Ev {
        Ev {
            sk: AtomicU64::new(0),
            t: AtomicU64::new(0),
            frame: AtomicU64::new(0),
            a: AtomicU64::new(0),
            b: AtomicU64::new(0),
            c: AtomicU64::new(0),
        }
    }
}

/// A moment, in ticks, and the event's own numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub(super) kind: u64,
    pub(super) t: u64,
    pub(super) frame: u64,
    pub(super) abc: [u64; 3],
}

/// The last `N` events. A writer takes a number with one atomic addition and writes its place; the collector reads from
/// where it stopped and counts what was overwritten before it got there.
pub(super) struct Events<const N: usize> {
    next: AtomicU64,
    ev: [Ev; N],
}

impl<const N: usize> Events<N> {
    pub(super) const fn new() -> Self {
        Events {
            next: AtomicU64::new(0),
            ev: [const { Ev::new() }; N],
        }
    }

    pub(super) fn push(&self, kind: u64, t: u64, frame: u64, abc: [u64; 3]) {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let e = &self.ev[(i % N as u64) as usize];
        e.sk.store(0, Ordering::Relaxed);
        e.t.store(t, Ordering::Relaxed);
        e.frame.store(frame, Ordering::Relaxed);
        e.a.store(abc[0], Ordering::Relaxed);
        e.b.store(abc[1], Ordering::Relaxed);
        e.c.store(abc[2], Ordering::Relaxed);
        e.sk.store(((i + 1) << 8) | (kind & 0xff), Ordering::Release);
    }

    /// How many were ever pushed.
    pub(super) fn pushed(&self) -> u64 {
        self.next.load(Ordering::Relaxed)
    }

    /// The events from number `from` on that are written, in order, and the number to go on from; and how many were gone
    /// (overwritten) before they were read. Stops at the first that is not written yet.
    pub(super) fn read_from(&self, from: u64) -> (Vec<Event>, u64, u64) {
        let end = self.pushed();
        let mut lost = 0;
        let mut at = from;
        if end.saturating_sub(at) > N as u64 {
            lost = end - N as u64 - at;
            at = end - N as u64;
        }
        let mut out = Vec::new();
        while at < end {
            let e = &self.ev[(at % N as u64) as usize];
            let sk = e.sk.load(Ordering::Acquire);
            if sk >> 8 != at + 1 {
                // Not written yet (or already another's: the ring went round).
                if sk >> 8 > at + 1 {
                    lost += 1;
                    at += 1;
                    continue;
                }
                break;
            }
            let ev = Event {
                kind: sk & 0xff,
                t: e.t.load(Ordering::Relaxed),
                frame: e.frame.load(Ordering::Relaxed),
                abc: [
                    e.a.load(Ordering::Relaxed),
                    e.b.load(Ordering::Relaxed),
                    e.c.load(Ordering::Relaxed),
                ],
            };
            if e.sk.load(Ordering::Acquire) != sk {
                lost += 1;
            } else {
                out.push(ev);
            }
            at += 1;
        }
        (out, at, lost)
    }
}

/// Events kept for the walk, at most.
const RECENT_MOST: usize = 300_000;

/// What the collector knows of the clock.
#[derive(Clone, Copy, Debug)]
pub(super) struct Clock {
    /// The tick the trace began at, the ticks a second, and the wall clock then (ms since 1970).
    pub(super) base: u64,
    pub(super) freq: u64,
    pub(super) epoch_ms: u64,
    /// The processor's time-stamp counter then.
    pub(super) tsc0: u64,
}

/// Closes frames: a row for the summary of each, a line in the frame file, and the events written since the last time.
pub(super) struct Trace {
    clock: Clock,
    /// The next frame to close, the last one closed's record, and its number.
    next: u64,
    prev: [u64; NF],
    prev_n: u64,
    /// The next event to read.
    events_next: u64,
    pub(super) lost: u64,
    rows: Vec<Row>,
    paths: Vec<Path>,
    /// The events of the last moments: the walk of a frame needs those of its whole period, which are read before the
    /// frame is closed.
    recent: Vec<Event>,
    frames_out: Option<Box<dyn Write + Send>>,
    events_out: Option<Box<dyn Write + Send>>,
}

impl Trace {
    pub(super) fn new(
        clock: Clock,
        first: u64,
        frames_out: Option<Box<dyn Write + Send>>,
        events_out: Option<Box<dyn Write + Send>>,
    ) -> Trace {
        let mut t = Trace {
            clock,
            next: first.max(1),
            prev: [0; NF],
            prev_n: 0,
            events_next: 0,
            lost: 0,
            rows: Vec::new(),
            paths: Vec::new(),
            recent: Vec::new(),
            frames_out,
            events_out,
        };
        t.heads();
        t
    }

    fn heads(&mut self) {
        let c = self.clock;
        if let Some(w) = self.frames_out.as_mut() {
            let _ = writeln!(
                w,
                "# victory crit trace v1: freq={} base_epoch_ms={}",
                c.freq, c.epoch_ms
            );
            let _ = writeln!(w, "{}", math::header());
        }
        if let Some(w) = self.events_out.as_mut() {
            let _ = writeln!(
                w,
                "# victory crit events v1: freq={} base_epoch_ms={}",
                c.freq, c.epoch_ms
            );
            let _ = writeln!(w, "# {}", math::EVENT_KINDS);
            let _ = writeln!(w, "# lane wait kinds: {}", math::KIND_NAMES.join(" "));
            let _ = writeln!(w, "t_us,kind,frame,a,b,c");
        }
    }

    /// Closes the frames up to `horizon` (those after it may still be written to) and writes the events pushed since the
    /// last time. `now` is the tick and `tsc` the time-stamp counter at this moment.
    pub(super) fn collect<const N: usize, const M: usize>(
        &mut self,
        slots: &Slots<N>,
        events: &Events<M>,
        horizon: u64,
        now: u64,
        tsc: u64,
    ) {
        let c = self.clock;
        let elapsed_us =
            (u128::from(now.saturating_sub(c.base)) * 1_000_000 / u128::from(c.freq.max(1))) as f64;
        let per_us = if elapsed_us > 100_000.0 {
            tsc.wrapping_sub(c.tsc0) as f64 / elapsed_us
        } else {
            0.0
        };
        let (read, at, lost) = events.read_from(self.events_next);
        self.events_next = at;
        self.lost += lost;
        if let Some(w) = self.events_out.as_mut() {
            for e in &read {
                let _ = writeln!(
                    w,
                    "{}",
                    math::event_line(e.kind, e.t, e.frame, e.abc, (c.base, c.freq))
                );
            }
        }
        self.recent.extend(read);
        let window = path::Window::new(&self.recent);
        while self.next <= horizon {
            let n = self.next;
            self.next += 1;
            let Some(cur) = slots.read(n) else {
                continue;
            };
            if let Some(w) = self.frames_out.as_mut() {
                let _ = writeln!(w, "{}", math::csv_line(n, &cur, c.base, c.freq, c.epoch_ms));
            }
            if self.prev_n + 1 == n {
                if let Some(row) = math::row(n, &self.prev, &cur, c.freq, per_us) {
                    self.rows.push(row);
                }
                if let Some(p) = path::analyse(n, &self.prev, &cur, &window, c.freq, per_us) {
                    self.paths.push(p);
                }
            }
            self.prev = cur;
            self.prev_n = n;
        }
        // Frames to come start at the last return: what happened a second before it is not needed again.
        let keep_from = self.prev[T_RET].saturating_sub(c.freq);
        self.recent.retain(|e| e.t >= keep_from);
        if self.recent.len() > RECENT_MOST {
            let excess = self.recent.len() - RECENT_MOST;
            self.recent.drain(..excess);
        }
        for w in [self.frames_out.as_mut(), self.events_out.as_mut()]
            .into_iter()
            .flatten()
        {
            if per_us > 0.0 {
                // (Comment lines: the readers skip them; the last one says what a cycle count is in time.)
                let _ = writeln!(
                    w,
                    "# tsc_per_us={per_us:.3} at_us={elapsed_us:.0} events_lost={}",
                    self.lost
                );
            }
            let _ = w.flush();
        }
    }

    /// The summary lines of the frames closed since the last time (the frames' split, then the walk's); the rows are used up.
    pub(super) fn summary(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let s = math::summarize(&self.rows);
        self.rows.clear();
        if let Some(mut line) = s.line() {
            if self.lost > 0 {
                line.push_str(&format!("; events lost to the ring: {}", self.lost));
            }
            out.push(line);
        }
        out.extend(s.phases_line());
        out.extend(crate::drvcall::line(s.frames));
        let ranking = path::rank(&self.paths);
        self.paths.clear();
        out.extend(ranking.line());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A writer the test can read.
    #[derive(Clone, Default)]
    struct Sink(Arc<Mutex<Vec<u8>>>);

    impl Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Sink {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    const FREQ: u64 = 10_000_000;

    fn t(ms: u64) -> u64 {
        ms * FREQ / 1000
    }

    #[test]
    fn a_stamp_for_a_frame_that_is_not_open_is_dropped() {
        let s: Slots<8> = Slots::new();
        s.add(3, W_ROOM, 5);
        assert!(s.read(3).is_none());
        s.open(3);
        assert!(s.is_open(3) && !s.is_open(11));
        s.add(3, W_ROOM, 5);
        s.add(3, W_ROOM, 7);
        assert_eq!(s.read(3).unwrap()[W_ROOM], 12);
        // Frame 11 takes the place of frame 3: what was there is gone, and a late stamp for frame 3 is dropped.
        s.open(11);
        assert!(s.read(3).is_none());
        s.add(3, W_ROOM, 100);
        assert_eq!(s.read(11).unwrap()[W_ROOM], 0);
    }

    #[test]
    fn first_keeps_the_earliest_last_the_latest_and_add_sums() {
        let s: Slots<4> = Slots::new();
        s.open(1);
        s.first(1, T_FIRST_SUBMIT, 50);
        s.first(1, T_FIRST_SUBMIT, 40);
        s.first(1, T_FIRST_SUBMIT, 60);
        s.last(1, T_LAST_SUBMIT, 70);
        s.last(1, T_LAST_SUBMIT, 65);
        s.put(1, PT_CYC, 9);
        s.put(1, PT_CYC, 8);
        let v = s.read(1).unwrap();
        assert_eq!(
            (v[T_FIRST_SUBMIT], v[T_LAST_SUBMIT], v[PT_CYC]),
            (50, 70, 8)
        );
    }

    #[test]
    fn many_threads_adding_lose_nothing() {
        let s: Arc<Slots<4>> = Arc::new(Slots::new());
        s.open(2);
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let s = s.clone();
                std::thread::spawn(move || {
                    for _ in 0..10_000 {
                        s.add(2, G_BUSY, 1);
                        s.last(2, G_DONE_LAST, 5);
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        let v = s.read(2).unwrap();
        assert_eq!((v[G_BUSY], v[G_DONE_LAST]), (40_000, 5));
    }

    #[test]
    fn events_come_out_in_order_and_once() {
        let e: Events<8> = Events::new();
        for i in 0..5 {
            e.push(math::EV_SEND, 100 + i, 7, [i, 0, 0]);
        }
        let (got, at, lost) = e.read_from(0);
        assert_eq!((got.len(), at, lost), (5, 5, 0));
        assert_eq!(
            got[3],
            Event {
                kind: math::EV_SEND,
                t: 103,
                frame: 7,
                abc: [3, 0, 0]
            }
        );
        e.push(math::EV_DONE, 200, 7, [1, 2, 3]);
        let (got, at, lost) = e.read_from(at);
        assert_eq!((got.len(), at, lost), (1, 6, 0));
        assert_eq!(got[0].kind, math::EV_DONE);
        assert_eq!(got[0].abc, [1, 2, 3]);
    }

    #[test]
    fn events_overwritten_before_they_are_read_are_counted_lost() {
        let e: Events<4> = Events::new();
        for i in 0..10 {
            e.push(math::EV_LANE_WAIT, i + 1, 1, [i, 0, 0]);
        }
        let (got, at, lost) = e.read_from(0);
        assert_eq!(lost, 6);
        assert_eq!(at, 10);
        let firsts: Vec<u64> = got.iter().map(|x| x.abc[0]).collect();
        assert_eq!(firsts, vec![6, 7, 8, 9]);
        // Nothing new: nothing to read.
        let (got, at2, lost2) = e.read_from(at);
        assert_eq!((got.len(), at2, lost2), (0, 10, 0));
    }

    fn clock() -> Clock {
        Clock {
            base: 1_000,
            freq: FREQ,
            epoch_ms: 1_700_000_000_000,
            tsc0: 0,
        }
    }

    /// Frame `n` of a lane-bound run: periods of 100 ms, the title at the present for 30 ms.
    fn frame(slots: &Slots<64>, n: u64) {
        let base = 1_000;
        slots.open(n);
        slots.put(n, T_CALL, base + t(100 * n - 30));
        slots.put(n, T_RET, base + t(100 * n));
        slots.put(n, W_PRESENT, t(30));
        slots.put(n, L_PRES_END, base + t(100 * n - 1));
        slots.add(n, LW_GROUP + math::G_CARD, t(25));
        slots.add(n, G_BUSY, t(60));
    }

    #[test]
    fn the_collector_closes_frames_up_to_the_horizon_writes_them_and_summarizes() {
        let slots: Slots<64> = Slots::new();
        let events: Events<16> = Events::new();
        for n in 1..=6 {
            frame(&slots, n);
        }
        events.push(math::EV_SEND, 1_000 + t(5), 3, [41, 0, 0]);
        let (fs, es) = (Sink::default(), Sink::default());
        let mut trace = Trace::new(
            clock(),
            1,
            Some(Box::new(fs.clone())),
            Some(Box::new(es.clone())),
        );
        trace.collect(&slots, &events, 4, 1_000 + t(600), 0);
        let frames = fs.text();
        let lines: Vec<&str> = frames.lines().filter(|l| !l.starts_with('#')).collect();
        // The header and four frames; frames 5 and 6 are not closed yet.
        assert_eq!(lines.len(), 1 + 4, "{frames}");
        assert!(lines[0].starts_with("n,epoch_ms,t_call_us"));
        assert!(lines[4].starts_with("4,"));
        assert!(es.text().contains("5000,1,3,41,0,0"), "{}", es.text());
        let lines = trace.summary();
        assert_eq!(lines.len(), 2, "{lines:?}");
        let line = lines[0].clone();
        // Frame 1 has no frame before it: three rows of 100 ms.
        assert!(
            line.contains("3 frames") && line.contains("period p50 100.0"),
            "{line}"
        );
        assert!(line.contains("bound by the lane 100 %"), "{line}");
        assert!(
            line.contains("lane-bound frame 100.0 ms = lane_cpu 75.0 card 25.0"),
            "{line}"
        );
        // Closing the rest later takes up where it stopped.
        trace.collect(&slots, &events, 6, 1_000 + t(700), 0);
        let lines = fs.text().lines().filter(|l| !l.starts_with('#')).count();
        assert_eq!(lines, 1 + 6);
        assert!(trace.summary()[0].contains("2 frames"));
        assert!(trace.summary().is_empty());
    }

    #[test]
    fn a_frame_that_lost_its_place_is_skipped_and_the_frame_after_it_has_no_row() {
        let slots: Slots<4> = Slots::new();
        let events: Events<4> = Events::new();
        // Frames 1 and 2 are closed; frame 3 was overwritten (it never was open); 4 and 5 are there.
        for n in [1u64, 2, 4, 5] {
            slots.open(n);
            slots.put(n, T_RET, 1_000 + t(100 * n));
            slots.put(n, T_CALL, 1_000 + t(100 * n - 10));
        }
        let mut trace = Trace::new(clock(), 1, None, None);
        trace.collect(&slots, &events, 5, 1_000 + t(600), 0);
        let line = trace.summary().remove(0);
        // A row needs the frame before it: only frame 5 follows a frame that was closed (4).
        assert!(line.contains("1 frames"), "{line}");
    }

    #[test]
    fn the_processor_cycle_rate_is_written_once_the_trace_is_old_enough() {
        let slots: Slots<4> = Slots::new();
        let events: Events<4> = Events::new();
        let fs = Sink::default();
        let mut trace = Trace::new(clock(), 1, Some(Box::new(fs.clone())), None);
        // Half a second of ticks and 1.8 G cycles: 3600 cycles a microsecond.
        trace.collect(&slots, &events, 0, 1_000 + t(500), 1_800_000_000);
        assert!(fs.text().contains("# tsc_per_us=3600.000"), "{}", fs.text());
        let early = Sink::default();
        let mut trace = Trace::new(clock(), 1, Some(Box::new(early.clone())), None);
        trace.collect(&slots, &events, 0, 1_000 + t(10), 36_000_000);
        assert!(!early.text().contains("tsc_per_us"));
    }
}

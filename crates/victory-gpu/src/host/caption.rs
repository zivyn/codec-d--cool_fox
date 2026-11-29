//! The window's caption with the frame statistics (" | VIctory 12 fps ...") appended once a second.
//!
//! Setting a window's text is a `WM_SETTEXT` sent to the thread that owns the window. For the window the title made that
//! is the title's thread, which may not pump for a long time (or ever, in a run: a title whose window thread is parked
//! left the caption bare for a whole run, 15 minutes, while the game ran fine). So a thread of ours does the setting,
//! presenting only leaves the newest text in a [`Slot`] and never waits, and the setting is `SendMessageTimeoutW` with a
//! timeout, so a window that does not answer costs this thread 500 ms and then the next text is tried, not for good.
//! Said in the log: the first time the text was set, and (once) that setting it timed out several times in a row.

use super::*;

use std::sync::{Condvar, Mutex as StdMutex, atomic::AtomicU64, atomic::Ordering};

/// What the statistics start with in the caption; what comes before is the game's own caption.
pub(super) const MARK: &str = " | VIctory ";

/// How long one try at setting the text waits for the window's thread, in milliseconds.
const TIMEOUT_MS: u32 = 500;

/// How many tries in a row run out of time before the log says so.
const STUCK_AFTER: u32 = 3;

/// Sets that went through, in all (the lane compares it from one second to the next).
pub(super) static SET_OK: AtomicU64 = AtomicU64::new(0);

/// The newest text for a window, left by the lane for the thread that sets it.
pub(super) struct Slot {
    next: StdMutex<Option<(usize, Vec<u16>)>>,
    ready: Condvar,
}

impl Slot {
    pub(super) const fn new() -> Self {
        Slot {
            next: StdMutex::new(None),
            ready: Condvar::new(),
        }
    }

    /// Leaves `text` (NUL-terminated) for `hwnd`, in place of an older one that was not taken; never waits for the setter.
    pub(super) fn put(&self, hwnd: usize, text: Vec<u16>) {
        *self.next.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd, text));
        self.ready.notify_one();
    }

    /// The newest text, waiting for one.
    pub(super) fn wait(&self) -> (usize, Vec<u16>) {
        let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(taken) = next.take() {
                return taken;
            }
            next = self.ready.wait(next).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    fn take(&self) -> Option<(usize, Vec<u16>)> {
        self.next.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// How one try at setting the text ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Outcome {
    Set,
    /// The window's thread did not answer in time (or is hung).
    TimedOut,
    /// There is no such window any more.
    Gone,
}

/// What the thread that sets the text keeps from try to try (and what it says).
#[derive(Default)]
pub(super) struct Setter {
    /// Tries in a row that ran out of time.
    timeouts: u32,
    /// Whether the first set was said.
    said_set: bool,
    /// Whether the run of timeouts was said.
    said_stuck: bool,
    /// The window of the last try.
    window: usize,
}

impl Setter {
    /// One try: `set` for `text` in `hwnd`, and what it says to the log.
    pub(super) fn step(
        &mut self,
        hwnd: usize,
        text: &[u16],
        set: &mut dyn FnMut(usize, &[u16]) -> Outcome,
    ) -> Outcome {
        if self.window != 0 && self.window != hwnd {
            tracing::info!(
                target: "victory_gpu::host",
                "the caption with the frame statistics now goes to window {hwnd:#x} (it went to {:#x})",
                self.window
            );
        }
        self.window = hwnd;
        let outcome = set(hwnd, text);
        match outcome {
            Outcome::Set => {
                SET_OK.fetch_add(1, Ordering::Relaxed);
                if !self.said_set {
                    self.said_set = true;
                    tracing::info!(
                        target: "victory_gpu::host",
                        "the window's caption now shows the frame statistics (window {hwnd:#x}, {} tries timed out before the first set): {}",
                        self.timeouts,
                        String::from_utf16_lossy(&text[..text.len().saturating_sub(1)])
                    );
                } else if self.said_stuck {
                    tracing::info!(
                        target: "victory_gpu::host",
                        "the window answered again after {} timed out tries: the caption shows the frame statistics",
                        self.timeouts
                    );
                }
                self.timeouts = 0;
                self.said_stuck = false;
            }
            Outcome::TimedOut => {
                self.timeouts += 1;
                if self.timeouts >= STUCK_AFTER && !self.said_stuck {
                    self.said_stuck = true;
                    tracing::warn!(
                        target: "victory_gpu::host",
                        "setting the window's caption ({hwnd:#x}) timed out {} times in a row ({TIMEOUT_MS} ms each): its thread is not pumping messages, so the frame rate is not shown in the caption (it is tried again every second)",
                        self.timeouts
                    );
                }
            }
            Outcome::Gone => {
                self.timeouts = 0;
            }
        }
        outcome
    }
}

/// Sets `text` (NUL-terminated) as the text of `hwnd`, waiting at most [`TIMEOUT_MS`] for the window's thread.
pub(super) fn set_text(hwnd: usize, text: &[u16]) -> Outcome {
    let hwnd = HWND(hwnd as *mut _);
    // SAFETY: a window handle (a stale one fails) and a NUL-terminated text that outlives the call, which does not return
    // before the window's thread has copied it or the time is up.
    unsafe {
        let mut result = 0usize;
        let sent = SendMessageTimeoutW(
            hwnd,
            WM_SETTEXT,
            WPARAM(0),
            LPARAM(text.as_ptr() as isize),
            SMTO_ABORTIFHUNG | SMTO_BLOCK,
            TIMEOUT_MS,
            Some(&raw mut result),
        );
        if sent.0 != 0 {
            Outcome::Set
        } else if IsWindow(Some(hwnd)).as_bool() {
            Outcome::TimedOut
        } else {
            Outcome::Gone
        }
    }
}

/// Starts the thread that sets the texts the lane leaves in `slot` (once).
pub(super) fn start(slot: &'static Slot) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-caption".into())
            .spawn(move || {
                let mut setter = Setter::default();
                loop {
                    let (hwnd, text) = slot.wait();
                    setter.step(hwnd, &text, &mut set_text);
                    // (A window that did not answer: the next text is one second away; not a busy loop.)
                }
            });
    });
}

/// The game's own caption out of `current`, the window's text: without the statistics this layer appended before.
pub(super) fn base(current: &[u16]) -> &[u16] {
    let mark: Vec<u16> = MARK.encode_utf16().collect();
    match current.windows(mark.len()).position(|w| w == mark) {
        Some(at) => &current[..at],
        None => current,
    }
}

/// Whether `current`, the window's text, has the statistics in it.
pub(super) fn has_statistics(current: &[u16]) -> bool {
    base(current).len() != current.len()
}

/// `base` with `statistics` after it, NUL-terminated.
pub(super) fn compose(base: &[u16], statistics: &str) -> Vec<u16> {
    let mut text: Vec<u16> = base
        .iter()
        .copied()
        .chain(statistics.encode_utf16())
        .collect();
    text.push(0);
    text
}

/// What the lane keeps of the window's caption from second to second.
#[derive(Default)]
pub(super) struct Watch {
    /// The window the text goes to.
    pub(super) target: usize,
    /// [`SET_OK`] as it was when the text was last read.
    ok_seen: u64,
    /// Reads in a row where a set had gone through since the one before and the statistics were not in the text.
    replaced: u32,
}

impl Watch {
    /// The window the text goes to this second: `presented`, the window of the swap chain, or the window the process has
    /// now if that one is gone, or its top-level window if it is a child.
    pub(super) fn window(&mut self, presented: HWND, find: impl FnOnce() -> Option<HWND>) -> HWND {
        // SAFETY: plain queries on a window handle (a stale one answers false or null).
        let hwnd = unsafe {
            if IsWindow(Some(presented)).as_bool() {
                let root = GetAncestor(presented, GA_ROOT);
                if root.0.is_null() { presented } else { root }
            } else {
                find().unwrap_or(presented)
            }
        };
        self.target = hwnd.0 as usize;
        hwnd
    }

    /// After a read of the window's text: says (once, at the third in a row) that a set that went through did not stay.
    pub(super) fn read(&mut self, current: &[u16]) {
        self.read_at(current, SET_OK.load(Ordering::Relaxed));
    }

    /// [`Watch::read`] with the number of sets that went through, in all, as of the read.
    fn read_at(&mut self, current: &[u16], ok: u64) {
        let set_since = ok > self.ok_seen;
        self.ok_seen = ok;
        if !set_since || has_statistics(current) {
            if has_statistics(current) {
                self.replaced = 0;
            }
            return;
        }
        self.replaced += 1;
        if self.replaced == 3 {
            tracing::warn!(
                target: "victory_gpu::host",
                "the window's caption was set {} times and each time the title had replaced it by the next second: the frame rate is not shown (window {:#x}, now \"{}\")",
                self.replaced,
                self.target,
                String::from_utf16_lossy(current)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn the_games_caption_is_what_comes_before_our_statistics() {
        let bare = wide("Some Title");
        assert_eq!(base(&bare), &bare[..]);
        assert!(!has_statistics(&bare));
        let set = wide("Some Title | VIctory 12 fps 83.4 ms/frame 4409 draws/frame");
        assert_eq!(String::from_utf16_lossy(base(&set)), "Some Title");
        assert!(has_statistics(&set));
        // An empty caption (the title had not named its window yet) and a caption shorter than the mark.
        assert_eq!(base(&[]), &[] as &[u16]);
        assert_eq!(base(&wide("ab")), &wide("ab")[..]);
        let composed = compose(base(&set), " | VIctory 13 fps");
        assert_eq!(*composed.last().unwrap(), 0);
        assert_eq!(
            String::from_utf16_lossy(&composed[..composed.len() - 1]),
            "Some Title | VIctory 13 fps"
        );
    }

    #[test]
    fn the_slot_keeps_only_the_newest_text_and_putting_never_waits() {
        let slot = Slot::new();
        let t = Instant::now();
        slot.put(1, compose(&wide("a"), ""));
        slot.put(2, compose(&wide("b"), ""));
        slot.put(3, compose(&wide("c"), ""));
        assert!(t.elapsed() < Duration::from_millis(200));
        assert_eq!(slot.wait(), (3, compose(&wide("c"), "")));
        assert_eq!(slot.take(), None);
    }

    #[test]
    fn a_window_that_never_answers_does_not_keep_later_texts_from_being_tried() {
        // The setter blocks in the first try (the window's thread not pumping); the lane keeps putting texts without
        // waiting; when the try ends (the time is up), the next one is the newest text, not the first.
        static SLOT: Slot = Slot::new();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (seen_tx, seen_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut setter = Setter::default();
            let mut calls = 0;
            let mut set = |hwnd: usize, text: &[u16]| {
                calls += 1;
                seen_tx
                    .send((hwnd, String::from_utf16_lossy(text)))
                    .unwrap();
                if calls == 1 {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Outcome::TimedOut
                } else {
                    Outcome::Set
                }
            };
            for _ in 0..2 {
                let (hwnd, text) = SLOT.wait();
                setter.step(hwnd, &text, &mut set);
            }
            setter.timeouts
        });
        SLOT.put(7, compose(&wide("t"), " | VIctory 1 fps"));
        entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let t = Instant::now();
        SLOT.put(7, compose(&wide("t"), " | VIctory 2 fps"));
        SLOT.put(8, compose(&wide("t"), " | VIctory 3 fps"));
        assert!(
            t.elapsed() < Duration::from_millis(500),
            "the lane waited for the setter"
        );
        release_tx.send(()).unwrap();
        assert_eq!(
            worker.join().unwrap(),
            0,
            "a set after the timeouts ends the run of them"
        );
        let seen: Vec<_> = seen_rx.try_iter().collect();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].1, "t | VIctory 1 fps\0");
        assert_eq!(seen[1], (8, "t | VIctory 3 fps\0".to_string()));
    }

    #[test]
    fn timeouts_in_a_row_are_counted_and_a_set_ends_the_run() {
        let mut setter = Setter::default();
        let text = compose(&wide("t"), "");
        let mut outcomes = vec![
            Outcome::TimedOut,
            Outcome::TimedOut,
            Outcome::TimedOut,
            Outcome::TimedOut,
            Outcome::Set,
            Outcome::Gone,
        ]
        .into_iter();
        let mut set = |_: usize, _: &[u16]| outcomes.next().unwrap();
        for want in [1, 2, 3, 4] {
            assert_eq!(setter.step(5, &text, &mut set), Outcome::TimedOut);
            assert_eq!(setter.timeouts, want);
        }
        assert!(setter.said_stuck, "said once at the third");
        assert!(!setter.said_set);
        assert_eq!(setter.step(5, &text, &mut set), Outcome::Set);
        assert_eq!(
            (setter.timeouts, setter.said_stuck, setter.said_set),
            (0, false, true)
        );
        assert_eq!(setter.step(6, &text, &mut set), Outcome::Gone);
        assert_eq!(setter.window, 6, "follows the window it was given");
    }

    #[test]
    fn a_window_that_is_gone_or_not_ours_is_not_a_timeout() {
        let outcome = set_text(0x7fff_fff0, &compose(&wide("t"), ""));
        assert_eq!(outcome, Outcome::Gone);
    }

    #[test]
    fn a_set_that_did_not_stay_is_told_from_one_that_went_unseen() {
        let mut watch = Watch::default();
        let bare = wide("Some Title");
        // No set since the last read: nothing to say however the text looks.
        for _ in 0..5 {
            watch.read_at(&bare, 0);
        }
        assert_eq!(watch.replaced, 0);
        // A set went through before each read and the text is bare: counted; one with the statistics resets it.
        watch.read_at(&bare, 1);
        watch.read_at(&bare, 2);
        assert_eq!(watch.replaced, 2);
        watch.read_at(&wide("Some Title | VIctory 1 fps"), 3);
        assert_eq!(watch.replaced, 0);
    }
}

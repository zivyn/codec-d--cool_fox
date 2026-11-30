//! Generic DirectInput gamepads: any pad Windows lists as a joystick (the
//! legacy `winmm` joystick API, which sees every HID gamepad that is not an
//! XInput one) read as a console pad. They are the last resort: used only
//! while XInput and the PlayStation pads list none (see [`super::Host`]), so
//! a pad that several APIs list is never two players.
//!
//! Joystick reports say which axis and which button numbers moved, not what
//! they are, so the mapping is the layout most generic pads share (the one
//! of Logitech's F310 in DirectInput mode and of the PS3-style clones):
//! buttons in the order X, A, B, Y, LB, RB, LT, RT, Back, Start, L3, R3,
//! the left stick on X/Y, the right stick on Z/R, the hat as the D-pad.
//! A pad that numbers its buttons otherwise is mapped wrongly; there is no
//! way to tell from here. `VICTORY_JOYSTICK=0` leaves these pads out.
//!
//! Looking for pads is slow (`winmm` takes its time over an empty id), so it
//! is not done on the thread that polls the pads for the title: a scan thread
//! of its own looks every [`SCAN`] and keeps the pads it found in a [`Roster`];
//! the poll reads the pads of that list and never scans. The scan thread
//! only works while the poll is asking (no PlayStation pad open).
//!
//! Written for this fork; the pure part ([`convert`], [`Roster`]) is tested,
//! the reading of real pads has not been tried on hardware.

use std::time::{Duration, Instant};

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// One reading of a joystick, as `winmm` gives it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Joy {
    /// X, Y, Z, R (right stick) in the pad's own range.
    pub axes: [u32; 4],
    /// Button `n` is bit `n`.
    pub buttons: u32,
    /// The hat in hundredths of a degree clockwise from up; 36000 and more
    /// (or the all-ones value `winmm` uses) is centred.
    pub hat: u32,
}

/// The range an axis reports in (`winmm` says it per pad).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Range {
    pub min: u32,
    pub max: u32,
}

impl Range {
    /// What `winmm` reports for a pad that does not say.
    pub const DEFAULT: Range = Range { min: 0, max: 65535 };
}

/// Buttons by their number (bit in [`Joy::buttons`]).
const BUTTONS: [(u32, u32); 10] = [
    (0, X),
    (1, A),
    (2, B),
    (3, Y),
    (4, LEFT_SHOULDER),
    (5, RIGHT_SHOULDER),
    (8, VIEW),
    (9, MENU),
    (10, LEFT_STICK),
    (11, RIGHT_STICK),
];
/// The trigger buttons: a digital trigger is all or nothing.
const LEFT_TRIGGER_BUTTON: u32 = 6;
const RIGHT_TRIGGER_BUTTON: u32 = 7;

/// An axis position as -1 to 1 (centre of its range 0, the low end -1),
/// `invert` for the Y axes, which `winmm` reports down-positive. A range that
/// says nothing (max not above min) reads as centred.
pub(super) fn axis(value: u32, range: Range, invert: bool) -> f32 {
    if range.max <= range.min {
        return 0.0;
    }
    let span = f64::from(range.max - range.min);
    let at = f64::from(value.clamp(range.min, range.max) - range.min);
    let v = at / span * 2.0 - 1.0;
    // The centre of an even range falls between two steps; a step off it is
    // not a nudge.
    let v = if v.abs() < 1.5 / span { 0.0 } else { v as f32 };
    if invert { -v } else { v }
}

/// The D-pad the hat shows: eighths of the circle, up first, clockwise.
pub(super) fn hat(hat: u32) -> u32 {
    if hat >= 36000 {
        return 0;
    }
    match ((hat + 2250) / 4500) % 8 {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => RIGHT | DOWN,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        _ => LEFT | UP,
    }
}

/// The console pad a joystick reading is.
pub(super) fn convert(joy: &Joy, ranges: &[Range; 4]) -> PadState {
    let pressed = |n: u32| joy.buttons >> n & 1 != 0;
    let trigger = |n: u32| if pressed(n) { 1.0 } else { 0.0 };
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|&&(n, _)| pressed(n))
            .fold(hat(joy.hat), |all, &(_, bit)| all | bit),
        left_trigger: trigger(LEFT_TRIGGER_BUTTON),
        right_trigger: trigger(RIGHT_TRIGGER_BUTTON),
        left_x: axis(joy.axes[0], ranges[0], false),
        left_y: axis(joy.axes[1], ranges[1], true),
        right_x: axis(joy.axes[2], ranges[2], false),
        right_y: axis(joy.axes[3], ranges[3], true),
    }
}

/// Microsoft's and Sony's vendor ids: their pads are read through XInput and
/// HID, with the layout they really have, never as a generic pad.
pub(super) fn known_vendor(vendor: u16) -> bool {
    matches!(vendor, 0x045E | 0x054C)
}

/// Asking about an empty joystick id is slow; look for new pads this often.
const SCAN: Duration = Duration::from_secs(2);

/// The longest wait between scans when no pad has been found for a while (`VICTORY_JOYSTICK_BACKOFF=1`).
const SCAN_MAX: Duration = Duration::from_secs(16);

/// The wait before the next scan, after `empty` scans in a row that found no pad listed. Without the backoff it is
/// [`SCAN`] always (a scan of the 16 ids takes some 55 ms of processor time in `winmm`, so a scan every 2 s is 0.028 core
/// for a machine that has no generic pad); with it the wait doubles for each empty scan, up to [`SCAN_MAX`]. A pad that
/// is listed makes it [`SCAN`] again (the scan then also finds a second pad, and one that stopped answering).
pub(super) fn scan_wait(backoff: bool, empty: u32) -> Duration {
    if !backoff {
        return SCAN;
    }
    SCAN.saturating_mul(1u32 << empty.min(3)).min(SCAN_MAX)
}

/// The scan thread sleeps through its turns once the poll has not asked for
/// this long (a PlayStation pad took over, or the title stopped polling).
const IDLE_AFTER: Duration = Duration::from_secs(6);

/// A pad found by the scan: its `winmm` id and the range of each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Found {
    pub id: u32,
    pub ranges: [Range; 4],
}

/// The pads the scan found, shared between the scan thread (which adds) and
/// the poll (which reads the list and drops a pad that stopped answering).
#[derive(Debug, Default)]
pub(super) struct Roster {
    found: Vec<Found>,
    /// When the poll last asked for the list.
    polled: Option<Instant>,
}

impl Roster {
    pub const fn new() -> Roster {
        Roster {
            found: Vec::new(),
            polled: None,
        }
    }

    /// The poll asks for the list at `now`.
    pub fn touch(&mut self, now: Instant) {
        self.polled = Some(now);
    }

    /// Whether no pad is listed.
    pub fn is_empty(&self) -> bool {
        self.found.is_empty()
    }

    /// Whether the scan should look for pads at `now`: the poll asked
    /// lately.
    pub fn wanted(&self, now: Instant) -> bool {
        self.polled
            .is_some_and(|at| now.saturating_duration_since(at) <= IDLE_AFTER)
    }

    pub fn has(&self, id: u32) -> bool {
        self.found.iter().any(|f| f.id == id)
    }

    /// Adds a pad; false when that id is listed already (the list is
    /// unchanged).
    pub fn add(&mut self, found: Found) -> bool {
        if self.has(found.id) {
            return false;
        }
        self.found.push(found);
        true
    }

    /// Drops pad `id`; false when it was not listed.
    pub fn lose(&mut self, id: u32) -> bool {
        let before = self.found.len();
        self.found.retain(|f| f.id != id);
        self.found.len() != before
    }

    /// Replaces what `out` holds with the list, in the order found; `out`'s
    /// room is reused.
    pub fn copy_to(&self, out: &mut Vec<Found>) {
        out.clear();
        out.extend_from_slice(&self.found);
    }
}

#[cfg(windows)]
pub(super) use host::{Joysticks, enabled};

#[cfg(windows)]
mod host {
    use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
    use std::time::Instant;

    use windows_sys::Win32::Media::Multimedia::{
        JOYCAPSW, JOYERR_NOERROR, JOYINFOEX, joyGetDevCapsW, joyGetNumDevs, joyGetPosEx,
    };

    use super::{Found, PadState, Range, Roster, convert, known_vendor};

    /// `JOY_RETURNALL`: every axis, the hat and the buttons.
    const RETURN_ALL: u32 = 0xFF;

    /// Joystick ids start here in the connection ids a pad gets, apart from
    /// the PlayStation pads' (which count up from 0).
    const ID_BASE: u64 = 1 << 32;

    /// `VICTORY_JOYSTICK=0` turns generic pads off.
    pub(in super::super) fn enabled() -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            !std::env::var("VICTORY_JOYSTICK").is_ok_and(|v| v.trim() == "0")
        });
        *ON
    }

    /// The pads found, for the poll and the scan thread.
    static ROSTER: Mutex<Roster> = Mutex::new(Roster::new());

    fn roster() -> MutexGuard<'static, Roster> {
        ROSTER.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The poll's side: the title's input thread reads the pads the scan
    /// thread listed, with the list copied into a buffer of its own, and
    /// never looks for pads itself.
    #[derive(Default)]
    pub(in super::super) struct Joysticks {
        found: Vec<Found>,
    }

    fn read(id: u32) -> Option<JOYINFOEX> {
        let mut info = JOYINFOEX {
            dwSize: size_of::<JOYINFOEX>() as u32,
            dwFlags: RETURN_ALL,
            ..Default::default()
        };
        // SAFETY: room for the reading, sized as `winmm` wants.
        (unsafe { joyGetPosEx(id, &mut info) } == JOYERR_NOERROR).then_some(info)
    }

    /// Looks at every joystick id (slow for the empty ones: only the scan
    /// thread does it) and lists the pads not listed yet.
    fn scan() {
        // SAFETY: plain query.
        let count = unsafe { joyGetNumDevs() }.min(16);
        for id in 0..count {
            if roster().has(id) || read(id).is_none() {
                continue;
            }
            let mut caps = JOYCAPSW::default();
            // SAFETY: room for the capabilities, sized as `winmm` wants.
            let ok =
                unsafe { joyGetDevCapsW(id as usize, &mut caps, size_of::<JOYCAPSW>() as u32) }
                    == JOYERR_NOERROR;
            // Packed fields are read by value.
            let (vendor, product) = (caps.wMid, caps.wPid);
            if ok && known_vendor(vendor) {
                continue;
            }
            let range = |min: u32, max: u32| {
                if ok && max > min {
                    Range { min, max }
                } else {
                    Range::DEFAULT
                }
            };
            let (xmin, xmax, ymin, ymax) = (caps.wXmin, caps.wXmax, caps.wYmin, caps.wYmax);
            let (zmin, zmax, rmin, rmax) = (caps.wZmin, caps.wZmax, caps.wRmin, caps.wRmax);
            let found = Found {
                id,
                ranges: [
                    range(xmin, xmax),
                    range(ymin, ymax),
                    range(zmin, zmax),
                    range(rmin, rmax),
                ],
            };
            if roster().add(found) {
                tracing::info!(id, vendor, product, "generic gamepad connected");
            }
        }
    }

    /// `VICTORY_JOYSTICK_BACKOFF=1`: the scan waits longer after each scan that finds no pad ([`scan_wait`]).
    fn backoff() -> bool {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("VICTORY_JOYSTICK_BACKOFF").is_ok_and(|v| v.trim() == "1")
        });
        *ON
    }

    /// The scan thread: looks every [`SCAN`] while the poll is asking.
    fn scan_loop() {
        let mut empty = 0u32;
        loop {
            if roster().wanted(Instant::now()) {
                scan();
                empty = if roster().is_empty() { empty.saturating_add(1) } else { 0 };
            }
            std::thread::sleep(super::scan_wait(backoff(), empty));
        }
    }

    impl Joysticks {
        /// The pads listed now, with connection ids; one that stopped
        /// answering is forgotten, and a new one is listed by the scan
        /// thread within [`SCAN`]. The first call starts that thread.
        pub(in super::super) fn pads(&mut self) -> Vec<(u64, PadState)> {
            static STARTED: LazyLock<()> = LazyLock::new(|| {
                if let Err(error) = std::thread::Builder::new()
                    .name("victory-joystick-scan".into())
                    .spawn(scan_loop)
                {
                    tracing::warn!(%error, "the generic gamepad scan thread did not start");
                }
            });
            {
                let mut roster = roster();
                roster.touch(Instant::now());
                roster.copy_to(&mut self.found);
            }
            LazyLock::force(&STARTED);
            let mut pads = Vec::new();
            for f in &self.found {
                let Some(info) = read(f.id) else {
                    if roster().lose(f.id) {
                        tracing::info!(id = f.id, "generic gamepad disconnected");
                    }
                    continue;
                };
                // Packed fields are read by value.
                let (x, y, z, r) = (info.dwXpos, info.dwYpos, info.dwZpos, info.dwRpos);
                let (buttons, hat) = (info.dwButtons, info.dwPOV);
                let joy = super::Joy {
                    axes: [x, y, z, r],
                    buttons,
                    hat,
                };
                pads.push((ID_BASE + u64::from(f.id), convert(&joy, &f.ranges)));
            }
            pads
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: [Range; 4] = [Range::DEFAULT; 4];

    fn joy(buttons: u32, hat: u32) -> Joy {
        Joy {
            axes: [32768; 4],
            buttons,
            hat,
        }
    }

    #[test]
    fn axes_run_from_minus_one_to_one_through_zero() {
        let r = Range::DEFAULT;
        assert_eq!(axis(0, r, false), -1.0);
        assert_eq!(axis(65535, r, false), 1.0);
        assert_eq!(axis(32768, r, false), 0.0);
        assert_eq!(axis(32767, r, false), 0.0);
        assert!((axis(49151, r, false) - 0.5).abs() < 1e-3);
        // Down-positive axes read up-positive.
        assert_eq!(axis(0, r, true), 1.0);
        assert_eq!(axis(65535, r, true), -1.0);
        // Values outside the range are held to it; a pad of another range
        // (here 8 bits) reads the same.
        assert_eq!(axis(70000, r, false), 1.0);
        let byte = Range { min: 0, max: 255 };
        assert_eq!(axis(255, byte, false), 1.0);
        assert_eq!(axis(0, byte, false), -1.0);
        assert!(axis(128, byte, false).abs() < 0.01);
        // A range that says nothing is centred.
        assert_eq!(axis(5, Range { min: 7, max: 7 }, false), 0.0);
        // A range that does not start at zero.
        let off = Range { min: 100, max: 300 };
        assert_eq!(axis(100, off, false), -1.0);
        assert_eq!(axis(300, off, false), 1.0);
        assert_eq!(axis(50, off, false), -1.0);
    }

    #[test]
    fn the_hat_is_the_d_pad_in_eighths() {
        assert_eq!(hat(0), UP);
        assert_eq!(hat(4500), UP | RIGHT);
        assert_eq!(hat(9000), RIGHT);
        assert_eq!(hat(13500), RIGHT | DOWN);
        assert_eq!(hat(18000), DOWN);
        assert_eq!(hat(22500), DOWN | LEFT);
        assert_eq!(hat(27000), LEFT);
        assert_eq!(hat(31500), LEFT | UP);
        // A little off a direction is still that direction; the sector of
        // up spans the north-west side of 0 too.
        assert_eq!(hat(35999), UP);
        assert_eq!(hat(2249), UP);
        assert_eq!(hat(2250), UP | RIGHT);
        // Centred, in both forms.
        assert_eq!(hat(36000), 0);
        assert_eq!(hat(0xFFFF), 0);
        assert_eq!(hat(u32::MAX), 0);
    }

    #[test]
    fn buttons_map_to_the_console_layout() {
        assert_eq!(convert(&joy(0, 0xFFFF), &R), PadState::default());
        let all_face = convert(&joy(0b1111, 0xFFFF), &R);
        assert_eq!(all_face.buttons, X | A | B | Y);
        let rest = convert(
            &joy(
                1 << 4 | 1 << 5 | 1 << 8 | 1 << 9 | 1 << 10 | 1 << 11,
                0xFFFF,
            ),
            &R,
        );
        assert_eq!(
            rest.buttons,
            LEFT_SHOULDER | RIGHT_SHOULDER | VIEW | MENU | LEFT_STICK | RIGHT_STICK
        );
        // Triggers are buttons here: all or nothing, and no console button.
        let triggers = convert(&joy(1 << 6, 0xFFFF), &R);
        assert_eq!(
            (
                triggers.left_trigger,
                triggers.right_trigger,
                triggers.buttons
            ),
            (1.0, 0.0, 0)
        );
        let triggers = convert(&joy(1 << 7, 0xFFFF), &R);
        assert_eq!((triggers.left_trigger, triggers.right_trigger), (0.0, 1.0));
        // Buttons above the twelfth press nothing.
        assert_eq!(convert(&joy(0xFFFF_F000, 0xFFFF), &R), PadState::default());
        // The hat joins the buttons.
        assert_eq!(convert(&joy(1 << 1, 9000), &R).buttons, A | RIGHT);
    }

    #[test]
    fn sticks_are_left_on_xy_and_right_on_zr_with_up_positive() {
        let mut reading = joy(0, 0xFFFF);
        // Left stick pushed right and up (Y is down-positive: low is up).
        reading.axes = [65535, 0, 32768, 32768];
        let pad = convert(&reading, &R);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
            (1.0, 1.0, 0.0, 0.0)
        );
        // Right stick pushed left and down.
        reading.axes = [32768, 32768, 0, 65535];
        let pad = convert(&reading, &R);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
            (0.0, 0.0, -1.0, -1.0)
        );
    }

    #[test]
    fn microsoft_and_sony_pads_are_not_read_as_generic_ones() {
        assert!(known_vendor(0x045E));
        assert!(known_vendor(0x054C));
        assert!(!known_vendor(0x046D));
        assert!(!known_vendor(0x0079));
    }

    fn found(id: u32) -> Found {
        Found {
            id,
            ranges: [Range::DEFAULT; 4],
        }
    }

    #[test]
    fn the_roster_lists_each_pad_once_in_the_order_found() {
        let mut roster = Roster::new();
        let mut out = vec![found(9)];
        roster.copy_to(&mut out);
        assert!(out.is_empty(), "the copy replaces what the buffer held");
        assert!(roster.add(found(3)));
        assert!(roster.add(found(1)));
        // A second scan finding the same id changes nothing.
        let other_ranges = Found {
            id: 3,
            ranges: [Range { min: 0, max: 255 }; 4],
        };
        assert!(!roster.add(other_ranges));
        assert!(roster.has(1) && roster.has(3) && !roster.has(2));
        roster.copy_to(&mut out);
        assert_eq!(out, vec![found(3), found(1)]);
    }

    #[test]
    fn a_pad_that_stopped_answering_is_dropped_and_can_come_back() {
        let mut roster = Roster::new();
        roster.add(found(0));
        roster.add(found(1));
        assert!(roster.lose(0));
        // Dropping it twice (the poll and the scan both noticed) is fine.
        assert!(!roster.lose(0));
        assert!(!roster.lose(7));
        let mut out = Vec::new();
        roster.copy_to(&mut out);
        assert_eq!(out, vec![found(1)]);
        // The next scan lists it again.
        assert!(roster.add(found(0)));
        roster.copy_to(&mut out);
        assert_eq!(out, vec![found(1), found(0)]);
    }

    #[test]
    fn the_copy_reuses_the_buffers_room() {
        let mut roster = Roster::new();
        (0..4).for_each(|id| _ = roster.add(found(id)));
        let mut out = Vec::new();
        roster.copy_to(&mut out);
        let room = out.capacity();
        let at = out.as_ptr();
        roster.lose(2);
        roster.copy_to(&mut out);
        assert_eq!((out.capacity(), out.as_ptr()), (room, at));
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn the_scan_waits_longer_each_time_it_finds_nothing_if_asked_to() {
        // Off: always the same wait, however many scans found nothing.
        for empty in [0, 1, 5, u32::MAX] {
            assert_eq!(scan_wait(false, empty), SCAN);
        }
        // On: 2 s, 4, 8, 16, then no more; a pad found (0 empty scans) is the 2 s again.
        let waits: Vec<u64> = (0..7).map(|n| scan_wait(true, n).as_secs()).collect();
        assert_eq!(waits, [2, 4, 8, 16, 16, 16, 16]);
        assert_eq!(scan_wait(true, u32::MAX), SCAN_MAX);
        assert!(scan_wait(true, 3) <= SCAN_MAX);
    }

    #[test]
    fn a_roster_says_whether_it_lists_a_pad() {
        let mut roster = Roster::new();
        assert!(roster.is_empty());
        assert!(roster.add(Found { id: 3, ranges: [Range::DEFAULT; 4] }));
        assert!(!roster.is_empty());
    }

    #[test]
    fn the_scan_works_only_while_the_poll_is_asking() {
        let mut roster = Roster::new();
        let t0 = Instant::now();
        // Nobody asked yet: nothing to look for.
        assert!(!roster.wanted(t0));
        roster.touch(t0);
        assert!(roster.wanted(t0));
        assert!(roster.wanted(t0 + SCAN * 2));
        assert!(roster.wanted(t0 + IDLE_AFTER));
        // The poll went quiet (a PlayStation pad took the slots).
        assert!(!roster.wanted(t0 + IDLE_AFTER + Duration::from_millis(1)));
        // It asks again: the scan wakes.
        roster.touch(t0 + Duration::from_secs(60));
        assert!(roster.wanted(t0 + Duration::from_secs(61)));
        // A clock reading from before the last ask is not an overflow.
        assert!(roster.wanted(t0));
    }
}

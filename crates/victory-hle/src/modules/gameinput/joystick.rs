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
//! Written for this fork; the pure part ([`convert`]) is tested, the reading
//! of real pads has not been tried on hardware.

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

#[cfg(windows)]
pub(super) use host::{Joysticks, enabled};

#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Media::Multimedia::{
        JOYCAPSW, JOYERR_NOERROR, JOYINFOEX, joyGetDevCapsW, joyGetNumDevs, joyGetPosEx,
    };

    use super::{PadState, Range, convert, known_vendor};

    /// `JOY_RETURNALL`: every axis, the hat and the buttons.
    const RETURN_ALL: u32 = 0xFF;

    /// Asking about an empty joystick id is slow; look for new pads this
    /// often.
    const SCAN: Duration = Duration::from_secs(2);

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

    struct Found {
        id: u32,
        ranges: [Range; 4],
    }

    #[derive(Default)]
    pub(in super::super) struct Joysticks {
        found: Vec<Found>,
        next_scan: Option<Instant>,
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

    impl Joysticks {
        fn scan(&mut self) {
            // SAFETY: plain query.
            let count = unsafe { joyGetNumDevs() }.min(16);
            for id in 0..count {
                if self.found.iter().any(|f| f.id == id) || read(id).is_none() {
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
                tracing::info!(id, vendor, product, "generic gamepad connected");
                self.found.push(Found {
                    id,
                    ranges: [
                        range(xmin, xmax),
                        range(ymin, ymax),
                        range(zmin, zmax),
                        range(rmin, rmax),
                    ],
                });
            }
        }

        /// The pads listed now, with connection ids; one that stopped
        /// answering is forgotten, and a new one is found within [`SCAN`].
        pub(in super::super) fn pads(&mut self) -> Vec<(u64, PadState)> {
            if self.next_scan.is_none_or(|at| Instant::now() >= at) {
                self.scan();
                self.next_scan = Some(Instant::now() + SCAN);
            }
            let mut pads = Vec::new();
            self.found.retain(|f| {
                let Some(info) = read(f.id) else {
                    tracing::info!(id = f.id, "generic gamepad disconnected");
                    return false;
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
                true
            });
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
}

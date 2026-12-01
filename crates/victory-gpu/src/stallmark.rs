//! The marks the lane-stall line (`crate::lanestall`, diagnostics builds) is given by the places that time themselves: the
//! numbers of the sub-steps and of the events, and the calls that note them, which do nothing in a build without
//! diagnostics (so a place may call them whatever the build).

use std::time::Instant;

/// The sub-steps (`step`); `crate::lanestall::LABELS` names them in this order.
pub(crate) const REFRESH_LOCK: usize = 0;
pub(crate) const REFRESH_WATCH: usize = 1;
pub(crate) const REFRESH_HOLD: usize = 2;
pub(crate) const SL_SET_OPTIONS: usize = 3;
pub(crate) const SL_TAGS: usize = 4;
pub(crate) const SL_LOCK: usize = 5;
pub(crate) const RESIZE: usize = 6;
pub(crate) const SL_STATE: usize = 7;
pub(crate) const TEXTURE_PASS: usize = 8;
pub(crate) const COUNT: usize = 9;

/// The events of a frame (`event`).
pub(crate) const RESIZED: u64 = 1;
pub(crate) const FRAMEGEN_SWITCHED: u64 = 1 << 1;
pub(crate) const FRAMEGEN_OFF_FOR_RESIZE: u64 = 1 << 2;

/// The lane spent the time since `began` at sub-step `what`. Only the lane is counted.
#[inline]
pub(crate) fn step(what: usize, began: Instant) {
    #[cfg(all(windows, any(test, feature = "diagnostics")))]
    crate::lanestall::step(what, began.elapsed().as_nanos() as u64);
    #[cfg(not(all(windows, any(test, feature = "diagnostics"))))]
    let _ = (what, began);
}

/// `bit` (an event above) happened in the lane's frame.
#[inline]
pub(crate) fn event(bit: u64) {
    #[cfg(all(windows, any(test, feature = "diagnostics")))]
    crate::lanestall::event(bit);
    #[cfg(not(all(windows, any(test, feature = "diagnostics"))))]
    let _ = bit;
}

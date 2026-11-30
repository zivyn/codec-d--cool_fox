//! A card budget of its own for the small title buffers (`VICTORY_CARD_SMALL_MB`; 0, the default, none).
//!
//! The copies of title buffers in the card's memory are made first come, first served, in one burst when the world loads,
//! under one cap of bytes ([`super::card_limits`]: 512 MB on an 8 GB card). The big ones come first (`VICTORY_CARD_BIG_FIRST`),
//! and in the fluid mode's steady state (a window-spot run, the world's load at frame 2997) 787 copies took 742 MB, 595 MB of
//! them in 41 buffers of 4 MiB and more, and the 3,312 buffers of 64 KiB that the title's tables, constants and job lists
//! live in (207 MB) were turned down by the cap and stayed in the PC's memory. A shader that reads a small table in the PC's
//! memory takes a trip over the bus for each dependent load (1 to 2 us on PCIe 3.0 x8); a tiny dispatch (the title has ~2,700
//! of them a frame, 4.7 us each) is a chain of such loads (command constants, descriptor, parameters, data, store). The same
//! small buffers' shader writes (17 MB in 123 ranges a frame) are the only ones the CPU still compares and snapshots itself.
//! Per byte they are the hottest memory the title has, and the cheapest to put on the card: 207 MB in all.
//!
//! With the switch on, a copy of at most `VICTORY_CARD_SMALL_KB` (256) KiB counts against its own budget, `VICTORY_CARD_SMALL_MB`,
//! and not against the cap, and the cap is no longer used up by them: the two budgets add up, and the texture queue keeps room
//! for both ([`kept_room`]). A small copy that finds its budget used up stays in the PC's memory as before (it is not tried
//! against the cap: the class a copy counts in must be the same when it is dropped, which is decided by its size alone). The
//! card's own line (97 hundredths of the budget) still applies to every copy, small or not.
//!
//! The decision is made when a copy is made, once per buffer, so the switch is read once (a process pair, not the in-process
//! A/B). Off, every function here gives what the code did before it.

use std::sync::atomic::{AtomicU64, Ordering};

use super::within_cap_at;

const MIB: u64 = 1 << 20;
const KIB: u64 = 1 << 10;

/// What `VICTORY_CARD_SMALL_KB` says when it says nothing: copies up to 256 KiB.
pub(super) const DEFAULT_BELOW_KB: u64 = 256;

/// The least and the most a threshold may be, in KiB: a copy is 64 KiB at the least, and 16 MiB is where the cap's own
/// margin for big copies begins.
const BELOW_KB: (u64, u64) = (64, 16 * 1024);

/// The two numbers of the switch, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Limits {
    /// The largest copy that counts as small.
    pub(super) below: u64,
    /// The small copies' budget: 0 is off.
    pub(super) most: u64,
}

/// The budget a copy counts against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Budget {
    /// The cap of [`super::card_limits`].
    General,
    /// `VICTORY_CARD_SMALL_MB`.
    Small,
}

/// [`Limits`] from the text of `VICTORY_CARD_SMALL_MB` and `VICTORY_CARD_SMALL_KB`. A number that does not parse is as unset.
pub(super) fn limits_from(mb: Option<&str>, kb: Option<&str>) -> Limits {
    let number = |s: Option<&str>| s.and_then(|v| v.trim().parse::<u64>().ok());
    let kb = number(kb)
        .unwrap_or(DEFAULT_BELOW_KB)
        .clamp(BELOW_KB.0, BELOW_KB.1);
    Limits {
        below: kb.saturating_mul(KIB),
        most: number(mb).unwrap_or(0).saturating_mul(MIB),
    }
}

/// The limits of this process (read once).
pub(super) fn limits() -> Limits {
    static LIMITS: std::sync::OnceLock<Limits> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let l = limits_from(
            std::env::var("VICTORY_CARD_SMALL_MB").ok().as_deref(),
            std::env::var("VICTORY_CARD_SMALL_KB").ok().as_deref(),
        );
        // `VICTORY_PLACE_AUTO`: with no number of its own the budget is a share of the budget the layer counts (the
        // governor's back-off and DLSS's margin are in it), the hottest class funded first (`crate::placeauto`).
        if l.most == 0 && crate::placeauto::on() {
            let budget = crate::host::host()
                .and_then(|h| h.video_memory())
                .map_or(0, |m| m[0]);
            let most =
                crate::placeauto::budgets(budget, false, crate::placeauto::config()).small;
            return Limits { most, ..l };
        }
        l
    })
}

/// The budget a copy of `size` bytes counts against: decided by the size alone, so that the copy that is dropped is counted
/// out of the budget it was counted in.
pub(super) fn budget_of(size: u64, l: Limits) -> Budget {
    if l.most > 0 && size <= l.below {
        Budget::Small
    } else {
        Budget::General
    }
}

/// Whether a copy of `size` bytes may be made: `general_held` bytes are held by the copies of the general budget, `small_held`
/// by the small ones, `most` is the cap and `big` the size from which a copy gets the big copies' margin ([`within_cap_at`]).
/// The class of the copy is [`budget_of`].
pub(super) fn admit(
    size: u64,
    general_held: u64,
    small_held: u64,
    most: u64,
    big: u64,
    l: Limits,
) -> bool {
    match budget_of(size, l) {
        Budget::Small => small_held.saturating_add(size) <= l.most,
        Budget::General => within_cap_at(general_held, size, most, big),
    }
}

/// The bytes the texture queue keeps free for copies not made yet: what is left of the cap (after the bytes held and those
/// turned down by the card's line, as before) and what is left of the small budget.
pub(super) fn kept_room(
    most: u64,
    seen: u64,
    general_held: u64,
    refused: u64,
    small_held: u64,
    l: Limits,
) -> u64 {
    let general = most
        .min(seen)
        .saturating_sub(general_held.saturating_add(refused));
    general.saturating_add(l.most.min(seen).saturating_sub(small_held))
}

/// Bytes of the copies alive that count in the small budget, and the copies made under it since the start.
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes the small budget holds.
pub(super) fn held() -> u64 {
    HELD[0].load(Ordering::Relaxed)
}

/// A copy of `size` bytes is counted in the small budget (before it is made); gives what the budget held before.
pub(super) fn counted(size: u64) -> u64 {
    HELD[0].fetch_add(size, Ordering::Relaxed)
}

/// A copy was made under the small budget.
pub(super) fn made() {
    HELD[1].fetch_add(1, Ordering::Relaxed);
}

/// A copy of `size` bytes left the small budget (refused after it was counted, or dropped).
pub(super) fn left(size: u64) {
    HELD[0].fetch_sub(size, Ordering::Relaxed);
}

/// The copies made under the small budget since the start, and the bytes it holds now (for the log).
pub(super) fn stats() -> (u64, u64) {
    (
        HELD[1].load(Ordering::Relaxed),
        HELD[0].load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const K64: u64 = 64 * KIB;
    const BIG: u64 = MIB;

    fn on(mb: u64) -> Limits {
        limits_from(Some(&mb.to_string()), None)
    }

    #[test]
    fn the_switch_reads_its_two_numbers_and_unset_is_off() {
        assert_eq!(
            limits_from(None, None),
            Limits {
                below: 256 * KIB,
                most: 0
            }
        );
        assert_eq!(
            limits_from(Some("256"), None),
            Limits {
                below: 256 * KIB,
                most: 256 * MIB
            }
        );
        assert_eq!(
            limits_from(Some(" 128 "), Some("64")),
            Limits {
                below: 64 * KIB,
                most: 128 * MIB
            }
        );
        // Not a number: as unset. A threshold is kept between a copy's least size and the big copies'.
        assert_eq!(
            limits_from(Some("many"), Some("lots")),
            Limits {
                below: 256 * KIB,
                most: 0
            }
        );
        assert_eq!(limits_from(Some("64"), Some("1")).below, 64 * KIB);
        assert_eq!(limits_from(Some("64"), Some("999999")).below, 16 * MIB);
        assert_eq!(limits_from(Some("0"), None).most, 0);
    }

    #[test]
    fn off_every_copy_is_counted_and_admitted_as_before() {
        let off = limits_from(None, None);
        for size in [
            K64,
            2 * K64,
            4 * K64,
            5 * K64,
            MIB,
            4 * MIB,
            16 * MIB,
            40 * MIB,
        ] {
            assert_eq!(budget_of(size, off), Budget::General);
            for held in [
                0,
                100 * MIB,
                511 * MIB,
                512 * MIB,
                700 * MIB,
                768 * MIB,
                2048 * MIB,
            ] {
                for most in [0, 512 * MIB, 2048 * MIB] {
                    // (Whatever the small held says: off, it is not looked at.)
                    for small_held in [0, 300 * MIB] {
                        assert_eq!(
                            admit(size, held, small_held, most, BIG, off),
                            within_cap_at(held, size, most, BIG),
                            "size {size} held {held} most {most}"
                        );
                    }
                }
            }
        }
        // The room the texture queue keeps is the old number.
        assert_eq!(
            kept_room(512 * MIB, 1 << 30, 300 * MIB, 20 * MIB, 0, off),
            192 * MIB
        );
        assert_eq!(
            kept_room(512 * MIB, 1 << 30, 600 * MIB, 20 * MIB, 0, off),
            0
        );
        assert_eq!(kept_room(4096 * MIB, 1 << 30, 0, 0, 0, off), 1 << 30);
    }

    #[test]
    fn a_small_copy_is_admitted_after_the_cap_is_used_up_and_does_not_use_it() {
        let l = on(256);
        let (most, cap_full) = (512 * MIB, 512 * MIB);
        // The cap is full: a copy of the general budget is turned down, a small one is not.
        assert!(!admit(512 * KIB, cap_full, 0, most, BIG, l));
        assert!(admit(K64, cap_full, 0, most, BIG, l));
        assert!(admit(256 * KIB, cap_full, 0, most, BIG, l));
        // 256 KiB and under is small, 320 KiB is not.
        assert_eq!(budget_of(256 * KIB, l), Budget::Small);
        assert_eq!(budget_of(320 * KIB, l), Budget::General);
        assert!(!admit(320 * KIB, cap_full, 0, most, BIG, l));
        // The small budget is a budget: the last copy that fits, and the first that does not.
        assert!(admit(K64, 0, 256 * MIB - K64, most, BIG, l));
        assert!(!admit(K64, 0, 256 * MIB - K64 + 1, most, BIG, l));
        // A small copy is not tried against the cap when its own budget is full, even where the cap has room.
        assert!(!admit(K64, 0, 256 * MIB, most, BIG, l));
    }

    #[test]
    fn the_big_copies_are_not_held_up_by_what_the_small_ones_hold() {
        let l = on(256);
        let most = 512 * MIB;
        // `general_held` is what the general budget holds (the small bytes are not in it): 3,312 small copies of 64 KiB
        // (207 MB) leave the whole cap to the others.
        assert!(admit(16 * MIB, 400 * MIB, 207 * MIB, most, BIG, l));
        assert_eq!(
            admit(16 * MIB, 400 * MIB, 207 * MIB, most, BIG, l),
            admit(16 * MIB, 400 * MIB, 0, most, BIG, l)
        );
        // The big copies' half-again margin is the cap's, unchanged.
        assert!(admit(20 * MIB, 700 * MIB, 0, most, BIG, l));
        assert!(!admit(20 * MIB, 760 * MIB, 0, most, BIG, l));
    }

    #[test]
    fn the_texture_queue_keeps_room_for_both_budgets() {
        let l = on(256);
        // Nothing made: the whole cap and the whole small budget.
        assert_eq!(kept_room(512 * MIB, 1 << 30, 0, 0, 0, l), 768 * MIB);
        // 600 MB of general copies and 207 MB of small ones: the general room is gone, 49 MB of the small is left.
        assert_eq!(
            kept_room(512 * MIB, 1 << 30, 600 * MIB, 0, 207 * MIB, l),
            49 * MIB
        );
        // The bytes the card's line turned down are given up from the general room, as before.
        assert_eq!(
            kept_room(512 * MIB, 1 << 30, 100 * MIB, 50 * MIB, 0, l),
            362 * MIB + 256 * MIB
        );
        // Never more than a session ever came to (the 1 GiB of the cap's own rule, for each).
        assert_eq!(kept_room(8192 * MIB, 1 << 30, 0, 0, 0, on(4096)), 2 << 30);
    }

    #[test]
    fn a_copy_leaves_the_budget_it_was_counted_in() {
        // The class is a function of the size alone, so what the drop subtracts is what the make added.
        let l = on(256);
        let (before_n, before_held) = stats();
        let at = counted(K64);
        assert!(at >= before_held);
        made();
        assert_eq!(stats().0, before_n + 1);
        assert!(held() >= K64);
        left(K64);
        assert_eq!(budget_of(K64, l), Budget::Small);
    }
}

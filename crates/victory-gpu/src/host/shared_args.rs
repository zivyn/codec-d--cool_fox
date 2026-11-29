//! Scratch that the host lists of one queue type share (`VICTORY_SCRATCH_SHARE=1`, VRAM3).
//!
//! Every host list that clamps an indirect execution owned, for as long as it lived, two device-local buffers
//! of its own: the places of its batches of clamped records (128 KiB a buffer, eight batches each, and a list
//! has 20 or so batches) and the card's copy of its indirect-work budget (256 bytes, in a committed buffer the
//! system rounds up to 64 KiB). At the end of a fluid-mode run that was 575 MB and 109 MB of the card (4,601
//! and 1,751 buffers: census sites `host.rs:5402` and `host.rs:5299`), growing by a hundred MB a minute while
//! the world loaded lists, for data that lives only from the list's first clamp to the end of its execution.
//!
//! What a list leaves there is of no use to anyone once its execution is over: a list writes its places in its
//! own clamp pass, right before the executions read them, and zeroes its budget words before its first clamp
//! and copies them out when it closes. So lists of one queue can write the same bytes one after the other, as
//! long as one list's executions are over before the next list's pass writes. That is what the states say:
//! each list leaves the buffer in the common state when it closes (`HostList::batches_common`,
//! `HostList::card_budget_out`) and takes it from there with a transition before its pass (the first clamp of
//! the recording), and a transition of a resource waits for the earlier uses of it in the state it leaves. So
//! the buffers are a few per queue type, shared by groups of lists (more than one so that the transition of a
//! list does not wait for the executions of every other list of the queue: a list waits only for the lists of
//! its group), and the lists keep nothing but a pointer to them.
//!
//! Not shared: across queue types. The title's compute lists are of the compute type and go to their own queue
//! with `VICTORY_ASYNC_COMPUTE=2`; a buffer used by both queues would have two owners at once.
//! A list whose recording has more batches than a group's buffer has places for gets private buffers for the
//! rest, as before.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The groups of lists that share one buffer of each kind per queue type.
pub(crate) const GROUPS: usize = 8;

/// The bytes of a group's buffer of batch places: 128 batches of [`crate::indirect::batch::JOBS`] jobs of
/// [`crate::indirect::batch::SLOT`] bytes.
pub(crate) const BATCH_BYTES: u64 = 2 << 20;

/// The bytes of a group's budget words (the system rounds the buffer up to 64 KiB).
const BUDGET_BYTES: u64 = 256;

const _: () = assert!(GROUPS == 8, "group_of takes three bits");
const _: () = assert!(
    BATCH_BYTES
        .is_multiple_of(crate::indirect::batch::JOBS as u64 * crate::indirect::batch::SLOT as u64)
);

/// What a shared buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The places of batches of clamped records.
    Batch,
    /// The card's copy of a list's indirect-work budget.
    Budget,
}

/// A switch of this file: `=1` on, `=0` off, unset follows `VICTORY_VRAM_LEAN` (`=1` turns on all of VRAM3's).
fn flag(name: &str) -> bool {
    match std::env::var(name).as_deref().map(str::trim) {
        Ok("1") => true,
        Ok("0") => false,
        _ => std::env::var("VICTORY_VRAM_LEAN").is_ok_and(|v| v.trim() == "1"),
    }
}

/// Whether the lists of a queue share their batch places and budget words (`VICTORY_SCRATCH_SHARE`; off by
/// default, until the pilot rows say what the barriers between groups cost).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_SCRATCH_SHARE"))
}

/// Whether a list's own batch buffers hold four batches (64 KiB, what the system gives a committed buffer
/// anyway) instead of eight (`VICTORY_BATCH_FIT`; on with [`on`]).
pub(crate) fn fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() || flag("VICTORY_BATCH_FIT"))
}

/// The group a list is in, by its identity.
pub(crate) fn group_of(identity: usize) -> usize {
    // (Fibonacci hashing: the top three bits of the product, for eight groups.)
    (((identity >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61) as usize
}

/// Where the buffer of `kind` for `compute` lists and `group` is in [`BUFFERS`].
fn slot_of(kind: Kind, compute: bool, group: usize) -> usize {
    (kind as usize * 2 + usize::from(compute)) * GROUPS + group % GROUPS
}

static BUFFERS: Mutex<[Option<ID3D12Resource>; 4 * GROUPS]> =
    Mutex::new([const { None }; 4 * GROUPS]);

/// The shared buffer of `kind` for the lists of the type `compute` is, in `group`: made the first time it is
/// asked for, in the common state (every list gives it back in that state).
pub(crate) fn buffer(kind: Kind, compute: bool, group: usize) -> Option<ID3D12Resource> {
    let slot = slot_of(kind, compute, group);
    let mut all = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buffer) = &all[slot] {
        return Some(buffer.clone());
    }
    let bytes = match kind {
        Kind::Batch => BATCH_BYTES,
        Kind::Budget => BUDGET_BYTES,
    };
    let made = super::host()?.uav_buffer(bytes)?;
    super::name(&made, || {
        format!("shared {kind:?} scratch of lists, compute {compute}, group {group}")
    });
    all[slot] = Some(made.clone());
    Some(made)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_queue_and_group_has_a_buffer_of_its_own() {
        let mut seen = std::collections::BTreeSet::new();
        for kind in [Kind::Batch, Kind::Budget] {
            for compute in [false, true] {
                for group in 0..GROUPS {
                    let slot = slot_of(kind, compute, group);
                    assert!(slot < 4 * GROUPS);
                    assert!(seen.insert(slot), "slot {slot} given twice");
                }
            }
        }
        assert_eq!(seen.len(), 4 * GROUPS);
    }

    #[test]
    fn a_list_stays_in_its_group_and_lists_spread_over_the_groups() {
        let mut count = [0usize; GROUPS];
        for i in 0..4096usize {
            // COM objects are at least 16-byte aligned and a few hundred bytes apart.
            let identity = 0x1f00_0000usize + i * 0x1c0;
            let g = group_of(identity);
            assert!(g < GROUPS);
            assert_eq!(g, group_of(identity), "a list's group never changes");
            count[g] += 1;
        }
        let (least, most) = (count.iter().min().unwrap(), count.iter().max().unwrap());
        assert!(
            *least > 4096 / GROUPS / 2 && *most < 4096 / GROUPS * 2,
            "uneven groups: {count:?}"
        );
    }

    #[test]
    fn a_group_buffer_holds_whole_batches() {
        let batch =
            u64::from(crate::indirect::batch::JOBS) * u64::from(crate::indirect::batch::SLOT);
        assert_eq!(BATCH_BYTES / batch, 128);
        assert_eq!(batch, 16 << 10);
    }
}

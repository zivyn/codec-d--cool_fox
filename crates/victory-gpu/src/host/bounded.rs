//! New card memory made resident within a bound (`crate::degrade`, HANG1).
//!
//! `ID3D12Device::MakeResident` does not return until the system has room for the memory: with the card at its
//! budget the system demotes other memory to make it, and the thread that asked stands in the call, the title's own
//! often (it makes a copy of a title buffer for each buffer the title creates, in the PC's memory too, and every one
//! of them is made resident). `EnqueueMakeResident` asks for the same and signals a fence when the memory is there:
//! the thread waits for the fence's event for as long as the bound allows and, past it, goes on without the memory:
//! the caller sees a failed allocation (E_OUTOFMEMORY, which its code answers already: no copy, no block, no draw
//! that reads it) and asks again later, and the request stays in the system's hands with its memory kept alive here
//! until the fence says it is done.

use std::sync::Mutex;
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, E_OUTOFMEMORY, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use crate::degrade::{self, Site, Start};

/// A request that ran out of time and is not done: its fence, event and memory are kept until it is.
struct Pending {
    fence: ID3D12Fence,
    event: HANDLE,
    value: u64,
    _keep: Vec<Option<ID3D12Pageable>>,
}
// SAFETY: D3D12 objects are free-threaded; the event is closed by whoever finds the fence done, under the lock.
unsafe impl Send for Pending {}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

/// What a wait that ran out or was refused answers: no memory.
pub(super) fn refused() -> windows::core::Error {
    windows::core::Error::from(E_OUTOFMEMORY)
}

/// Lets go of the requests that are done since. Never waits for the lock.
fn reap() {
    let Ok(mut pending) = PENDING.try_lock() else {
        return;
    };
    if pending.is_empty() {
        return;
    }
    pending.retain(|p| {
        // SAFETY: a plain query of a live fence.
        let done = unsafe { p.fence.GetCompletedValue() } >= p.value;
        if done {
            // SAFETY: our event, not waited on by anybody.
            unsafe {
                let _ = CloseHandle(p.event);
            }
        }
        !done
    });
}

/// How many requests that ran out are still not done.
#[allow(dead_code)]
pub(super) fn pending() -> usize {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The milliseconds of a bound, for `WaitForSingleObject` (1 at least, and not the value that means for ever).
fn millis(bound: Duration) -> u32 {
    bound.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32
}

/// The share of the card's budget, in percent, from which new memory is made resident with a bound
/// (`VICTORY_ROOM_PRESSED_PERCENT`, 90).
fn pressed_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        degrade::parse_ms(
            std::env::var("VICTORY_ROOM_PRESSED_PERCENT")
                .ok()
                .as_deref(),
            90,
        )
        .min(100)
    })
}

/// Whether the card's use is at [`pressed_percent`] of its budget (the budget less what DLSS and frame generation keep).
fn pressed() -> bool {
    let Some([budget, used, ..]) = crate::host::host().and_then(|h| h.video_memory()) else {
        return false;
    };
    u128::from(used) * 100 >= u128::from(budget) * u128::from(pressed_percent())
}

/// `MakeResident` of `objects` that comes back in the time the bound allows: `Err` of E_OUTOFMEMORY when it ran out
/// (the objects are being made resident still) or the breaker has refused the wait.
pub(super) fn make_resident(
    device: &ID3D12Device,
    objects: &[Option<ID3D12Pageable>],
) -> windows::core::Result<()> {
    reap();
    // The card has room (the call is the 2 ms it was, and the system does not demote anything for it): as before.
    // Only a card that is close to its budget, or a wait that ran out lately, takes the way with a bound.
    let start = if pressed() || degrade::tripped(Site::Resident) {
        degrade::begin(Site::Resident)
    } else {
        Start::Off
    };
    resident_with(
        start,
        // SAFETY: live heaps and resources of the device's.
        || unsafe { device.MakeResident(objects) },
        // SAFETY: as above; the fence and the event are made there and kept if the request is not done.
        |allowed| unsafe { enqueue_and_wait(device, objects, allowed) },
    )
}

/// [`make_resident`] with the two ways to do it as closures: `plain` (the system's call, which comes back when the
/// memory is there) and `bounded` (asks, waits at most as long as it is told, and says whether the memory is there).
fn resident_with(
    start: Start,
    plain: impl FnOnce() -> windows::core::Result<()>,
    bounded: impl FnOnce(Duration) -> windows::core::Result<bool>,
) -> windows::core::Result<()> {
    match start {
        Start::Off => plain(),
        Start::Refused => Err(refused()),
        Start::Wait(ticket) => match bounded(ticket.allowed()) {
            Ok(true) => {
                ticket.finish(true);
                Ok(())
            }
            Ok(false) => {
                ticket.finish(false);
                Err(refused())
            }
            Err(e) => {
                // Answered at once (a refusal of the system's own): no time was lost.
                ticket.finish(true);
                Err(e)
            }
        },
    }
}

/// `true`: resident. `false`: not within `allowed`; the request is kept until the fence says it is done.
///
/// # Safety
/// `objects` are live heaps or resources of `device`.
unsafe fn enqueue_and_wait(
    device: &ID3D12Device,
    objects: &[Option<ID3D12Pageable>],
    allowed: Duration,
) -> windows::core::Result<bool> {
    // SAFETY: the calls below are made on live objects of ours.
    unsafe {
        let Ok(device3) = device.cast::<ID3D12Device3>() else {
            // No way to ask without waiting: as before.
            return device.MakeResident(objects).map(|()| true);
        };
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let queued = device3
            .EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, objects, &fence, 1)
            .and_then(|()| fence.SetEventOnCompletion(1, event));
        if let Err(e) = queued {
            let _ = CloseHandle(event);
            return Err(e);
        }
        if fence.GetCompletedValue() >= 1
            || WaitForSingleObject(event, millis(allowed)) == WAIT_OBJECT_0
        {
            let _ = CloseHandle(event);
            return Ok(true);
        }
        PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Pending {
                fence,
                event,
                value: 1,
                _keep: objects.to_vec(),
            });
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bound_is_at_least_a_millisecond_and_never_the_value_that_waits_for_ever() {
        assert_eq!(millis(Duration::ZERO), 1);
        assert_eq!(millis(Duration::from_millis(500)), 500);
        assert_eq!(millis(Duration::from_secs(10_000_000)), u32::MAX - 1);
    }

    /// The simulated full budget: the system never makes the room. The request comes back "no memory" within the bound
    /// and the ones after it are not even asked while the breaker is open.
    #[test]
    fn a_full_budget_gives_no_memory_within_the_bound_and_never_blocks_for_ever() {
        static GATE: degrade::Gate = degrade::Gate::new();
        let bound = Duration::from_millis(100);
        let asked = std::cell::Cell::new(0u32);
        let full = |allowed: Duration| {
            asked.set(asked.get() + 1);
            // The thread waits for a fence that is never signalled, for as long as it is allowed.
            std::thread::sleep(allowed);
            Ok(false)
        };
        let never =
            || -> windows::core::Result<()> { panic!("the plain call is the unbounded one") };
        let began = std::time::Instant::now();
        let first = resident_with(
            degrade::begin_with(&GATE, Some(bound), "test: new memory", "none made"),
            never,
            full,
        );
        let took = began.elapsed();
        assert_eq!(first.unwrap_err().code(), E_OUTOFMEMORY);
        assert!(
            took >= bound && took < bound * 20,
            "within the bound: {took:?}"
        );
        let began = std::time::Instant::now();
        for _ in 0..50 {
            let again = resident_with(
                degrade::begin_with(&GATE, Some(bound), "test: new memory", "none made"),
                never,
                full,
            );
            assert_eq!(again.unwrap_err().code(), E_OUTOFMEMORY);
        }
        assert_eq!(asked.get(), 1, "the breaker held the others off");
        assert!(
            began.elapsed() < bound,
            "refused at once: {:?}",
            began.elapsed()
        );
    }

    /// With the bound off the plain call is made, as before.
    #[test]
    fn with_the_bound_off_the_plain_call_is_made() {
        static GATE: degrade::Gate = degrade::Gate::new();
        let made = resident_with(
            degrade::begin_with(&GATE, None, "off", "none"),
            || Ok(()),
            |_| panic!("not asked"),
        );
        assert!(made.is_ok());
    }

    /// An answer that comes in time, and one that is a refusal of the system's own, do not open the breaker.
    #[test]
    fn answers_in_time_leave_the_breaker_closed() {
        static GATE: degrade::Gate = degrade::Gate::new();
        let start = || {
            degrade::begin_with(
                &GATE,
                Some(Duration::from_millis(100)),
                "test: in time",
                "none",
            )
        };
        assert!(resident_with(start(), || Ok(()), |_| Ok(true)).is_ok());
        let refused_by_system = resident_with(
            start(),
            || Ok(()),
            |_| Err(windows::core::Error::from(E_OUTOFMEMORY)),
        );
        assert!(refused_by_system.is_err());
        assert!(matches!(start(), Start::Wait(_)), "closed");
        assert_eq!(GATE.totals(), (0, 0));
    }

    /// The device of the software adapter (the CI has no card) makes memory resident at once: the bounded form
    /// answers as the plain one does, and leaves nothing pending.
    #[test]
    fn memory_that_is_made_resident_in_time_leaves_nothing_pending() {
        let Some(host) = crate::host::host() else {
            return; // no host device here
        };
        let before = pending();
        // (A shared buffer is made resident by this very function, and waited for through the mapping queue.)
        let (buffer, _) = host.shared_buffer(1 << 16).expect("a buffer");
        let pageable: ID3D12Pageable = buffer.cast().unwrap();
        make_resident(&host.device, &[Some(pageable.clone())]).expect("resident in time");
        // The way with a bound, asked for directly (the card at hand is not close to its budget): resident in time.
        // SAFETY: a live buffer of the device's.
        let enqueued =
            unsafe { enqueue_and_wait(&host.device, &[Some(pageable)], Duration::from_secs(10)) };
        assert!(matches!(enqueued, Ok(true)), "{enqueued:?}");
        assert_eq!(pending(), before);
    }
}

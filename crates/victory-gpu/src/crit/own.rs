//! Where a title thread's time goes inside OUR code (`VICTORY_TITLE_OWN=1`, with `VICTORY_CRIT`; TITLE6).
//!
//! The title's own frame is a chain of waits across its job threads (TITLE2: the present thread stands in imports for 99 %
//! of it). The chain reader (`crit-chain.py`, `title6-chain.py` outside the repository) knew, for each stretch a thread ran
//! between two long waits, its processor cycles and the wall time, and could not say what the rest of the stretch was:
//! short waits, our write-fault handler, our calls, our locks, or the thread simply not being on a processor. This module
//! books the parts that are ours, per thread, exclusive of one another:
//!
//! - **fault**: the write-fault handler (guards opened; the title's stores to blocks we watch), without its wait
//! - **fault wait**: waiting for a stripe of the guards inside the handler
//! - **mem**: the title's memory imports (`XMemMapPhysicalPages`, unmap, scatter, alias maps, virtual alloc/free)
//! - **lock**: a counted lock (`lockstat`) that had to be waited for, taken out of whatever scope it happened in
//! - **descriptor, queue, page map, fence, file, audio**: the title's entry points of those families
//! - **waits**: every wait of the title's imports, of any length (`crit::wait_end`)
//!
//! A scope is two stamps of the performance counter and two thread-local stores; nothing else is taken (no cycle read, no
//! atomic but the totals of a numbered title thread). Off (the usual case) a scope is one load of a flag.
//!
//! Each thread keeps cumulative counters. With the trace on, a long wait's end (kind 10) and a wake (kind 11) of a title
//! thread are followed by a **kind 16** event of the same moment that carries them (microseconds, 21 bits each, wrapping:
//! the reader differences two of a thread). The 5 s line (`lines`) says the sums over all title threads, a frame.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::math;

/// What a stretch of a title thread's time is booked to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Cat {
    Fault,
    FaultWait,
    Mem,
    Lock,
    Descriptor,
    Queue,
    PageMap,
    Fence,
    File,
    Audio,
    Yield,
}

impl Cat {
    /// From a number (the bridge for the host crate): anything unknown is "other" (the audio slot).
    pub(crate) fn from_u8(n: u8) -> Cat {
        match n {
            0 => Cat::Fault,
            1 => Cat::FaultWait,
            2 => Cat::Mem,
            3 => Cat::Lock,
            4 => Cat::Descriptor,
            5 => Cat::Queue,
            6 => Cat::PageMap,
            7 => Cat::Fence,
            8 => Cat::File,
            10 => Cat::Yield,
            _ => Cat::Audio,
        }
    }
}

pub(crate) const CATS: usize = 11;
/// The index of the waits in the cumulative arrays (after the categories).
const WAITS: usize = CATS;
const NAMES: [&str; CATS] = [
    "write-fault handler (without its wait)",
    "waiting for the guards in the handler",
    "memory calls (map, unmap, alias, scatter)",
    "counted locks waited for",
    "descriptors (create, copy)",
    "queue (execute, signal, wait, present)",
    "page-mapping copies",
    "fences (value, event on completion)",
    "file reads",
    "audio",
    "yields (Sleep(0), SwitchToThread: the processor given away)",
];
const NONE: u8 = u8::MAX;

/// 0: not looked at yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether it is on: `VICTORY_TITLE_OWN=1` with the trace (`VICTORY_CRIT`); read once.
#[inline]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = super::on() && std::env::var_os("VICTORY_TITLE_OWN").is_some_and(|v| v == "1");
    // Only the first to look decides: a state set meanwhile (the tests force it on) is not written over.
    match STATE.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed) {
        Ok(_) => on,
        Err(now) => now == 2,
    }
}

/// The performance counter; in tests a thread can put its own clock in its place (`FAKE`), so that the booking can be checked
/// to the tick, with no wait that a loaded machine could stretch.
#[inline]
fn now_ticks() -> u64 {
    #[cfg(test)]
    if let Some(t) = FAKE.with(Cell::get) {
        return t;
    }
    super::ticks()
}

thread_local! {
    /// The category the thread is in now and since when (ticks).
    static CUR: Cell<(u8, u64)> = const { Cell::new((NONE, 0)) };
    /// Ticks booked by this thread to each category, and the waits (last).
    static ACC: Cell<[u64; CATS + 1]> = const { Cell::new([0; CATS + 1]) };
    /// Tests only: this thread's own clock, in ticks, while one is set.
    #[cfg(test)]
    static FAKE: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Ticks booked, and entries, by all numbered title threads.
static TOTAL: [AtomicU64; CATS + 1] = [const { AtomicU64::new(0) }; CATS + 1];
static CALLS: [AtomicU64; CATS + 1] = [const { AtomicU64::new(0) }; CATS + 1];

fn add(index: usize, ticks: u64) {
    ACC.with(|a| {
        let mut v = a.get();
        v[index] += ticks;
        a.set(v);
    });
    if super::chain::numbered() {
        TOTAL[index].fetch_add(ticks, Relaxed);
    }
}

/// The thread is in category `cat` until the guard drops (what it interrupts is booked up to here and goes on after).
pub(crate) struct Scope {
    prev: u8,
    live: bool,
}

#[inline]
pub(crate) fn scope(cat: Cat) -> Scope {
    if !on() {
        return Scope { prev: NONE, live: false };
    }
    enter(cat)
}

#[inline(never)]
fn enter(cat: Cat) -> Scope {
    let now = now_ticks();
    let (prev, since) = CUR.with(Cell::get);
    if prev != NONE {
        add(usize::from(prev), now.saturating_sub(since));
    }
    CUR.with(|c| c.set((cat as u8, now)));
    if super::chain::numbered() {
        CALLS[cat as usize].fetch_add(1, Relaxed);
    }
    Scope { prev, live: true }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.live {
            return;
        }
        let now = now_ticks();
        let (cur, since) = CUR.with(Cell::get);
        if cur != NONE {
            add(usize::from(cur), now.saturating_sub(since));
        }
        CUR.with(|c| c.set((self.prev, now)));
    }
}

/// Whether the calling thread is a numbered title thread and the books are on: what the descriptor detail
/// (`crate::descriptor::cost`) counts for.
#[inline]
pub(crate) fn title_thread() -> bool {
    on() && super::chain::numbered()
}

/// Ticks in microseconds (for the descriptor detail line).
pub(crate) fn ticks_us(ticks: u64) -> u64 {
    super::ticks_to_us(ticks)
}

/// A counted lock was waited for `ns`, ending now: taken out of the scope the thread is in.
pub(crate) fn lock_wait(ns: u64) {
    if !on() {
        return;
    }
    let now = now_ticks();
    let waited = ns_to_ticks(ns);
    let (cur, since) = CUR.with(Cell::get);
    let began = now.saturating_sub(waited);
    if cur != NONE && began > since {
        add(usize::from(cur), began - since);
    }
    add(Cat::Lock as usize, waited);
    if super::chain::numbered() {
        CALLS[Cat::Lock as usize].fetch_add(1, Relaxed);
    }
    CUR.with(|c| c.set((cur, now.max(since))));
}

/// A wait of one of the title's imports ended, `ticks` long (any length).
pub(crate) fn wait(ticks: u64) {
    if !on() {
        return;
    }
    // A thread that waits in the title's imports is a title thread: it has a number from now on.
    super::chain::thread_index();
    add(WAITS, ticks);
    CALLS[WAITS].fetch_add(1, Relaxed);
}

fn ns_to_ticks(ns: u64) -> u64 {
    super::ns_to_ticks_at(ns, super::freq())
}

/// The thread's counters in microseconds, as the kind 16 event carries them: the waits; the three of the fault handler
/// and memory calls; the locks, the other families, the yields.
fn counters() -> [u64; 7] {
    let acc = ACC.with(Cell::get);
    let us = |i: usize| super::ticks_to_us(acc[i]);
    let other = [Cat::Descriptor, Cat::Queue, Cat::PageMap, Cat::Fence, Cat::File, Cat::Audio]
        .iter()
        .map(|c| acc[*c as usize])
        .sum::<u64>();
    [
        us(WAITS),
        us(Cat::Fault as usize),
        us(Cat::FaultWait as usize),
        us(Cat::Mem as usize),
        super::ticks_to_us(other),
        us(Cat::Lock as usize),
        us(Cat::Yield as usize),
    ]
}

/// Packs [`counters`] for the event (`math::pack_own`).
pub(crate) fn snapshot(src: u64, t: u64, frame: u64, tidx: u32) {
    if !on() {
        return;
    }
    let abc = math::pack_own(src, tidx, counters());
    super::EV.push(math::EV_OWN, t, frame, abc);
}

/// The 5 s lines: thread-ms a frame over all title threads, by where the time went.
pub(crate) fn lines(frames: f64) -> Vec<String> {
    if !on() || frames < 1.0 {
        return Vec::new();
    }
    let take = |i: usize| (TOTAL[i].swap(0, Relaxed), CALLS[i].swap(0, Relaxed));
    let ms = |ticks: u64| super::ticks_to_us(ticks) as f64 / 1000.0 / frames;
    let mut parts = Vec::new();
    let (w, wn) = take(WAITS);
    for (i, name) in NAMES.iter().enumerate() {
        let (t, n) = take(i);
        parts.push(format!("{name} {:.2} ms ({:.0} calls)", ms(t), n as f64 / frames));
    }
    let mut lines = vec![format!(
        "title threads, where time goes in our code, thread-ms a frame over {frames:.0} frames (VICTORY_TITLE_OWN; scopes are exclusive of one another, the threads' sums, not the chain): waits in the title's imports {:.2} ms ({:.0} a frame); {}",
        ms(w),
        wn as f64 / frames,
        parts.join("; ")
    )];
    lines.extend(crate::descriptor::cost::lines(frames));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn force_on() {
        STATE.store(2, Relaxed);
    }

    /// Keeps the thread on a processor for `ms` (a sleep can run long on a loaded machine).
    fn spin(ms: u64) {
        let began = std::time::Instant::now();
        while began.elapsed() < std::time::Duration::from_millis(ms) {
            std::hint::spin_loop();
        }
    }

    /// This thread's own clock for the books (`FAKE`): time moves only when the test says so, so what is booked is exact and
    /// no preemption, slow sleep or loaded runner can change it. Put away when dropped (also on a failed assertion).
    struct FakeClock;

    impl FakeClock {
        fn start(at: u64) -> FakeClock {
            FAKE.with(|f| f.set(Some(at)));
            FakeClock
        }

        fn advance(&self, ticks: u64) {
            FAKE.with(|f| f.set(Some(f.get().expect("the clock is set") + ticks)));
        }
    }

    impl Drop for FakeClock {
        fn drop(&mut self) {
            FAKE.with(|f| f.set(None));
        }
    }

    /// What each category was booked since `before`, in ticks.
    fn booked(before: [u64; CATS + 1]) -> [u64; CATS + 1] {
        let after = ACC.with(Cell::get);
        std::array::from_fn(|i| after[i] - before[i])
    }

    #[test]
    fn a_scope_books_its_own_time_and_gives_back_what_it_interrupted() {
        force_on();
        let clock = FakeClock::start(1_000);
        let before = ACC.with(Cell::get);
        {
            let _outer = scope(Cat::Descriptor);
            clock.advance(100);
            {
                let _inner = scope(Cat::Fault);
                clock.advance(50);
            }
            clock.advance(30);
        }
        // The inner 50 ticks are the fault's alone; the outer got its 100 and 30, not the whole 180.
        let got = booked(before);
        assert_eq!(got[Cat::Fault as usize], 50, "fault {got:?}");
        assert_eq!(got[Cat::Descriptor as usize], 130, "descriptor {got:?}");
        assert_eq!(got.iter().sum::<u64>(), 180, "nothing else is booked {got:?}");
        // Nothing is open after both are dropped, and time outside every scope is nobody's.
        assert_eq!(CUR.with(Cell::get).0, NONE);
        clock.advance(10_000);
        assert_eq!(booked(before), got);
        // Three deep, with a sibling: each category gets what ran while it was the innermost, in total the time that passed.
        let before = ACC.with(Cell::get);
        {
            let _a = scope(Cat::Queue);
            clock.advance(10);
            {
                let _b = scope(Cat::Mem);
                clock.advance(20);
                {
                    let _c = scope(Cat::Fault);
                    clock.advance(5);
                }
                clock.advance(7);
            }
            {
                let _d = scope(Cat::Fence);
                clock.advance(3);
            }
            clock.advance(4);
        }
        let got = booked(before);
        assert_eq!(
            [Cat::Queue, Cat::Mem, Cat::Fault, Cat::Fence].map(|c| got[c as usize]),
            [14, 27, 5, 3],
            "{got:?}"
        );
        assert_eq!(got.iter().sum::<u64>(), 49, "{got:?}");
        assert_eq!(CUR.with(Cell::get).0, NONE);
    }

    /// The same books on the real clock, with only the bounds no stall can break: a thread that is kept off its processor
    /// makes a scope longer (never shorter than the spin inside it) and cannot make the books hold more than passed.
    #[test]
    fn on_the_real_clock_the_books_hold_at_least_the_spin_and_never_more_than_passed() {
        force_on();
        let before = ACC.with(Cell::get);
        let began = super::super::ticks();
        {
            let _outer = scope(Cat::Descriptor);
            spin(5);
            {
                let _inner = scope(Cat::Fault);
                spin(5);
            }
            spin(5);
        }
        let ended = super::super::ticks();
        let got = booked(before);
        let us = |i: usize| super::super::ticks_to_us(got[i]);
        // At least the spins (a margin for the two clocks' rounding); no upper bound: a stall adds to the scope it falls in.
        assert!(us(Cat::Fault as usize) >= 4_000, "fault {}", us(Cat::Fault as usize));
        assert!(us(Cat::Descriptor as usize) >= 9_000, "descriptor {}", us(Cat::Descriptor as usize));
        // Exclusive: the two together are inside the time that passed, not more (the inner time is not in the outer as well).
        let together = got[Cat::Fault as usize] + got[Cat::Descriptor as usize];
        assert!(together <= ended - began, "{together} of {}", ended - began);
        assert_eq!(CUR.with(Cell::get).0, NONE);
    }

    #[test]
    fn a_lock_wait_is_taken_out_of_the_scope_it_happened_in() {
        force_on();
        let waited = ns_to_ticks(6_000_000);
        assert!(waited > 2, "a clock that ticks");
        let clock = FakeClock::start(5_000);
        let before = ACC.with(Cell::get);
        {
            let _s = scope(Cat::Mem);
            // The stretch includes the wait: the memory call keeps what came before it, and what comes after.
            clock.advance(waited + 4_000);
            lock_wait(6_000_000);
            clock.advance(300);
        }
        let got = booked(before);
        assert_eq!(got[Cat::Lock as usize], waited, "lock {got:?}");
        assert_eq!(got[Cat::Mem as usize], 4_300, "mem {got:?}");
        // A wait longer than the scope has run (it began before the scope did): the scope keeps nothing of it.
        let before = ACC.with(Cell::get);
        {
            let _s = scope(Cat::Fence);
            clock.advance(waited / 2);
            lock_wait(6_000_000);
            clock.advance(11);
        }
        let got = booked(before);
        assert_eq!(got[Cat::Lock as usize], waited, "lock {got:?}");
        assert_eq!(got[Cat::Fence as usize], 11, "fence {got:?}");
        assert_eq!(CUR.with(Cell::get).0, NONE);
    }

    #[test]
    fn the_counters_ride_a_kind_16_event_and_come_out_the_same() {
        let c = [123_456_789_012u64, 5, 2_000_000, 7, 1_999_999, 3, 0];
        let [a, b, cc] = math::pack_own(11, 77, c);
        let (src, tidx, got) = math::unpack_own(a, b, cc);
        assert_eq!((src, tidx), (11, 77));
        assert_eq!(got[0], 123_456_789_012);
        // 21 bits, wrapping.
        assert_eq!(got[2], 2_000_000);
        assert_eq!(got[3], 7);
        assert_eq!(got[4], 1_999_999);
        assert_eq!(got[5], 3);
    }
}

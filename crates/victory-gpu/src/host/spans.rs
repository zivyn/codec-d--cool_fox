//! Diagnostics: how long the card itself works on our submissions, by its own
//! timestamps (`VICTORY_CARD_SPANS=1`). The clock of the frame line
//! (`card_clock_line`) counts from the call that sends a submission to the
//! moment a thread of ours wakes behind its last signal: the time the system
//! takes to hand a submission to the card and to report it done is in it, 40
//! times a frame. Here two lists made once, of nothing but a timestamp, stand
//! around each submission.
//!
//! The stamps around our own passes (`pass_slot`) are in every build, not only
//! the diagnostics one: the runs that measure the card's time are of the release
//! exe too, and a line that only the other exe prints was never in their logs.

// (Without diagnostics the stamps around submissions and the title's own timestamps are not used.)
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Host;

/// Submissions stamped before the first stamps are read and used again.
const SPANS: usize = 512;

/// The stamps of one queue's submissions.
pub(super) struct Spans {
    /// The queue the stamps are on (its own clock: the calibration and the frequency are its).
    queue: ID3D12CommandQueue,
    _allocator: ID3D12CommandAllocator,
    _heap: ID3D12QueryHeap,
    _back: ID3D12Resource,
    /// The mapped results, two a submission.
    data: usize,
    lists: Vec<ID3D12CommandList>,
    ticks_per_ms: f64,
    next: usize,
    sums: Sums,
    /// With `VICTORY_CARD_GAPS=1`: what the CPU did around each stamped submission, by slot; the slot given last;
    /// the card's clock against the PC's; and what the gaps add up to.
    calls: Vec<Calls>,
    given: usize,
    clock: Clock,
    gaps: Gaps,
}

// SAFETY: free-threaded objects and a mapping only read behind a lock.
unsafe impl Send for Spans {}

/// What the stamps read so far add up to.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Sums {
    /// Submissions, ticks the card worked on them, ticks between them.
    count: u64,
    busy: u64,
    between: u64,
    /// Ticks of the longest one, and the last one's end.
    longest: u64,
    last: u64,
}

impl Sums {
    /// A submission that ran from `start` to `end` (card ticks), after those
    /// before it. The start's stamp may be of before the last one's end: the
    /// part before that end is the last one's.
    fn add(&mut self, start: u64, end: u64) {
        if start == 0 || end < start {
            return;
        }
        let start = start.max(self.last);
        let took = end.saturating_sub(start);
        if self.last != 0 {
            self.between += start - self.last;
        }
        self.count += 1;
        self.busy += took;
        self.longest = self.longest.max(took);
        self.last = end.max(self.last);
    }
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_SPANS").is_some_and(|v| v == "1" || v == "2") || gaps_on())
}

/// `VICTORY_CARD_GAPS=1`: what the card's idle between two brackets of stamps is made of, by the CPU's own times of the
/// calls of `ExecuteCommandLists` (implies the stamps of `VICTORY_CARD_SPANS=1`). See [`Gaps`].
pub(crate) fn gaps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_GAPS").is_some_and(|v| v == "1"))
}

/// `VICTORY_CARD_SPANS=2`: besides the stamps of `1`, a stamp behind every list of a submission (`Host::lap_lists`).
fn laps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_SPANS").is_some_and(|v| v == "2"))
}

static SPANS_MADE: Mutex<Option<Option<Spans>>> = Mutex::new(None);

/// The stamps of the compute queue's submissions (`VICTORY_ASYNC_COMPUTE=2`), made of lists of the compute type: kept
/// apart, so that [`overlap`] can tell how long the two queues worked at the same moment.
static SPANS_C_MADE: Mutex<Option<Option<Spans>>> = Mutex::new(None);

impl Host {
    /// The lists that go in front of and behind a submission about to be
    /// sent to the drawing queue, if stamps are asked for.
    pub(super) fn span_lists(&self) -> Option<[ID3D12CommandList; 2]> {
        self.stamp_lists(&SPANS_MADE, &self.queue, false)
    }

    /// The same for a submission about to be sent to the compute queue `queue` of `VICTORY_ASYNC_COMPUTE=2`: lists of
    /// the compute type, a ring of their own, and the compute queue's clock. Only the sums of the two queues' stamps
    /// are read together ([`overlap`]); the card's working time of the frame line stays the drawing queue's.
    pub(super) fn span_lists_compute(&self, queue: &ID3D12CommandQueue) -> Option<[ID3D12CommandList; 2]> {
        self.stamp_lists(&SPANS_C_MADE, queue, true)
    }

    fn stamp_lists(
        &self,
        ring: &'static Mutex<Option<Option<Spans>>>,
        queue: &ID3D12CommandQueue,
        compute: bool,
    ) -> Option<[ID3D12CommandList; 2]> {
        if !on() {
            return None;
        }
        let mut made = ring.lock().unwrap_or_else(|e| e.into_inner());
        let spans = made
            .get_or_insert_with(|| {
                self.make_spans(queue, compute)
                    .inspect_err(|e| tracing::warn!(error = %e, compute, "no stamps around submissions"))
                    .ok()
            })
            .as_mut()?;
        let i = spans.next;
        spans.next = (i + 1) % SPANS;
        // The stamps of the submission that had these lists, that many
        // submissions ago: long done.
        // SAFETY: inside the mapping; written by the card at whole words.
        let (start, end) = unsafe {
            let at = (spans.data as *mut u64).add(2 * i);
            let read = (at.read_volatile(), at.add(1).read_volatile());
            at.write_volatile(0);
            at.add(1).write_volatile(0);
            read
        };
        let before = spans.sums.last;
        spans.sums.add(start, end);
        if gaps_on() && !compute {
            let calls = std::mem::take(&mut spans.calls[i]);
            spans.read_gap(&self.queue, before, start, end, calls);
        }
        spans.given = i;
        Some([spans.lists[2 * i].clone(), spans.lists[2 * i + 1].clone()])
    }

    fn make_spans(&self, queue: &ID3D12CommandQueue, compute: bool) -> windows::core::Result<Spans> {
        let device = &self.device;
        let kind = if compute { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT };
        // SAFETY: plain object creation; lists of one allocator recorded one
        // after the other.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2 * SPANS as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let back = self.read_back_buffer(16 * SPANS as u64).ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 16 * SPANS);
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            crate::owners::allocator(&allocator);
            let mut lists = Vec::with_capacity(2 * SPANS);
            for i in 0..2 * SPANS as u32 {
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i, 1, &back, u64::from(i) * 8);
                list.Close()?;
                lists.push(list.cast()?);
            }
            let frequency = queue.GetTimestampFrequency()?;
            let (mut card, mut pc) = (0, 0);
            queue.GetClockCalibration(&mut card, &mut pc)?;
            Ok(Spans {
                queue: queue.clone(),
                _allocator: allocator,
                _heap: heap,
                _back: back,
                data: data as usize,
                lists,
                ticks_per_ms: frequency as f64 / 1000.0,
                next: 0,
                sums: Sums::default(),
                calls: vec![Calls::default(); SPANS],
                given: 0,
                clock: Clock { card0: card, pc0: pc, card, pc, reads: 0, card_frequency: frequency as f64, pc_frequency: pc_frequency() },
                gaps: Gaps::default(),
            })
        }
    }
}

/// What the CPU did around one stamped submission (`VICTORY_CARD_GAPS=1`), in ticks of the PC's counter: when the call
/// of `ExecuteCommandLists` that sent its lists was entered, and when it and the signals behind it had returned; the
/// same for the call that sent its sync list (0: no such call), the slot of the stamps of that plan's passes, and
/// whether the bytes of its sends crossed on a copy queue (the drawing queue stood behind a wait for them).
#[derive(Clone, Copy, Default)]
struct Calls {
    enter: u64,
    ret: u64,
    sync_enter: u64,
    sync_ret: u64,
    slot: Option<usize>,
    staged: bool,
}

/// The card's clock against the PC's: two calibrations (the first one made with the stamps, the latest one renewed
/// every few submissions) and the two frequencies. The rate between the calibrations is used once they are two
/// seconds apart, the nominal ratio before.
struct Clock {
    card0: u64,
    pc0: u64,
    card: u64,
    pc: u64,
    reads: u32,
    card_frequency: f64,
    pc_frequency: f64,
}

impl Clock {
    /// A fresh calibration every 64th read.
    fn refresh(&mut self, queue: &ID3D12CommandQueue) {
        self.reads = self.reads.wrapping_add(1);
        if self.reads % 64 != 1 {
            return;
        }
        self.renew(queue);
    }

    /// A fresh calibration now.
    fn renew(&mut self, queue: &ID3D12CommandQueue) {
        let (mut card, mut pc) = (0u64, 0u64);
        // SAFETY: a plain query with valid out pointers.
        if unsafe { queue.GetClockCalibration(&mut card, &mut pc) }.is_ok() {
            self.card = card;
            self.pc = pc;
        }
    }

    /// PC ticks per tick of the card.
    fn rate(&self) -> f64 {
        let (dcard, dpc) = (self.card.saturating_sub(self.card0), self.pc.saturating_sub(self.pc0));
        if dpc as f64 > 2.0 * self.pc_frequency && dcard > 0 {
            dpc as f64 / dcard as f64
        } else {
            self.pc_frequency / self.card_frequency
        }
    }

    /// A moment of the card's clock as a moment of the PC's counter.
    fn pc(&self, card: u64) -> f64 {
        self.pc as f64 + (i128::from(card) - i128::from(self.card)) as f64 * self.rate()
    }
}

/// The PC counter's ticks per second.
fn pc_frequency() -> f64 {
    let mut ticks = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut ticks) };
    ticks.max(1) as f64
}

/// A stretch `(a, b)` of the PC's counter in which the card had nothing to run, before work that a call of
/// `ExecuteCommandLists` entered at `e` and returned at `r` gave it: the time before the call was entered (the CPU had
/// not sent it yet), the time inside the call, and the time after it returned (the work was handed over and the card
/// had not begun it: idle with work queued). The three add up to `b - a`.
fn split_stretch(a: f64, b: f64, e: f64, r: f64) -> (f64, f64, f64) {
    let r = r.max(e);
    ((e.min(b) - a).max(0.0), (r.min(b) - e.max(a)).max(0.0), (b - r.max(a)).max(0.0))
}

/// What the card's idle between brackets (the stamps line's "idle between them") is made of, since the last
/// frame-rate line (`VICTORY_CARD_GAPS=1`), in ticks of the PC's counter. Between the back stamp of a submission and
/// the front stamp of the next there is the sync list of the next one (a list of ours: it sends the bytes the title
/// wrote up to the copies in the card's memory and hashes them), which the stamps count as idle; what is left is
/// told apart by what the CPU was doing at the time with the call that gave the card its next work.
#[derive(Default)]
struct Gaps {
    /// Submissions read, and those with a gap before them.
    submissions: u64,
    gapped: u64,
    /// The gaps, in all.
    total: f64,
    /// Of it: our sync lists running (how many, and how many with their bytes crossing on a copy queue).
    sync: f64,
    synced: u64,
    staged: u64,
    /// Of it: the card with nothing handed over, the CPU not yet in the call.
    nothing: f64,
    /// Of it: the CPU inside the call that gave it the work.
    in_call: f64,
    /// Of it: the work handed over and not begun.
    handed: f64,
    /// Of `handed`: what stood before a sync list whose bytes crossed on a copy queue.
    handed_staged: f64,
    /// Stretches of `handed` over 100 us, and the longest one.
    long: u64,
    longest: f64,
}

impl Gaps {
    /// A stretch `(a, b)` before work whose call was entered at `enter` and returned at `ret`; `long` ticks make a long one.
    fn stretch(&mut self, (a, b): (f64, f64), enter: u64, ret: u64, staged: bool, long: f64) {
        if b <= a {
            return;
        }
        let (nothing, in_call, handed) = split_stretch(a, b, enter as f64, ret as f64);
        self.nothing += nothing;
        self.in_call += in_call;
        self.handed += handed;
        if staged {
            self.handed_staged += handed;
        }
        if handed > long {
            self.long += 1;
        }
        self.longest = self.longest.max(handed);
    }
}

/// The six stamps of a plan's passes (its sync list's begin, after its sends, after its hash passes, the compare's
/// begin and end, after the sends' copies), if the slot is made.
fn pass_stamps(slot: usize) -> Option<[u64; PASS_STAMPS]> {
    let made = PASSES_MADE.lock().unwrap_or_else(|e| e.into_inner());
    let passes = made.as_ref()?.as_ref()?;
    // SAFETY: inside the mapping; written by the card at whole words; a slot is not used again for 4,096 plans.
    Some(unsafe {
        let at = (passes.data as *const u64).add(slot * PASS_STAMPS);
        std::array::from_fn(|i| at.add(i).read_volatile())
    })
}

impl Spans {
    /// Every submission the ring still holds that ran, as `(start, end)` in milliseconds of the PC's counter (the card's
    /// clock of this queue, calibrated now). A slot the card has not finished writing (an end of 0) is left out.
    fn intervals_ms(&mut self) -> Vec<(f64, f64)> {
        self.clock.renew(&self.queue);
        let per_ms = self.clock.pc_frequency / 1000.0;
        let mut out = Vec::with_capacity(SPANS);
        for i in 0..SPANS {
            // SAFETY: inside the mapping; written by the card at whole words.
            let (start, end) = unsafe {
                let at = (self.data as *const u64).add(2 * i);
                (at.read_volatile(), at.add(1).read_volatile())
            };
            if start == 0 || end < start {
                continue;
            }
            out.push((self.clock.pc(start) / per_ms, self.clock.pc(end) / per_ms));
        }
        out
    }

    /// The submission that ran from `start` to `end` (the card's ticks) after one that ended at `before`, and what the
    /// CPU did to send it (`VICTORY_CARD_GAPS=1`).
    fn read_gap(&mut self, queue: &ID3D12CommandQueue, before: u64, start: u64, end: u64, c: Calls) {
        if before == 0 || start == 0 || end < start || c.enter == 0 {
            return;
        }
        self.clock.refresh(queue);
        self.gaps.submissions += 1;
        let (p, f) = (self.clock.pc(before), self.clock.pc(start));
        if f <= p {
            return;
        }
        self.gaps.gapped += 1;
        self.gaps.total += f - p;
        let long = self.clock.pc_frequency / 10_000.0;
        let sync = c
            .slot
            .and_then(pass_stamps)
            .filter(|s| c.sync_enter != 0 && s[0] != 0 && s[2] >= s[0])
            .map(|s| (self.clock.pc(s[0]), self.clock.pc(s[2])));
        match sync {
            Some((from, to)) if from < f && to > p => {
                let (from, to) = (from.max(p), to.min(f));
                self.gaps.sync += to - from;
                self.gaps.synced += 1;
                self.gaps.staged += u64::from(c.staged);
                self.gaps.stretch((p, from), c.sync_enter, c.sync_ret, c.staged, long);
                self.gaps.stretch((to, f), c.enter, c.ret, false, long);
            }
            _ => self.gaps.stretch((p, f), c.enter, c.ret, false, long),
        }
    }

    /// The line of what the gaps were made of since the last one.
    fn gap_line(&mut self, frames: f64) {
        let g = std::mem::take(&mut self.gaps);
        let waits: Vec<u64> = WAITS.iter().map(|w| w.swap(0, Ordering::Relaxed)).collect();
        if g.submissions == 0 {
            return;
        }
        let hz = self.clock.pc_frequency;
        let ms = |t: f64| t / hz * 1000.0 / frames;
        let n = |c: u64| c as f64 / frames;
        let by = wait_site::NAMES
            .iter()
            .zip(&waits)
            .map(|(name, &w)| format!("{name} {:.1}", n(w)))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            "the card's idle between brackets, by what ran in it and what the CPU was doing (VICTORY_CARD_GAPS=1, the stamps against the PC's counter; {:.1} submissions a frame, {:.1} with a gap): {:.1} ms in all = our sync lists running {:.1} ms in {:.1} lists ({:.1} with their bytes crossing on a copy queue) + nothing handed over yet, the CPU not in the call {:.1} ms + the CPU inside the call {:.1} ms + handed over and not begun {:.1} ms (the idle with work queued: {:.1} stretches a frame over 100 us, the longest {:.0} us; {:.1} ms of it before a sync list behind the copy queue); GPU-side waits queued on the drawing queue per frame: {by}",
            n(g.submissions),
            n(g.gapped),
            ms(g.total),
            ms(g.sync),
            n(g.synced),
            n(g.staged),
            ms(g.nothing),
            ms(g.in_call),
            ms(g.handed),
            n(g.long),
            g.longest / hz * 1e6,
            ms(g.handed_staged),
        );
    }
}

/// Where a wait is put on the drawing queue (`VICTORY_CARD_GAPS=1` counts them: none stands between a submission's
/// lists unless one of these switches is on).
pub(crate) mod wait_site {
    /// The sync list behind the copy of its bytes on the copy queue (`VICTORY_SEND_COPYQ`).
    pub const STAGE: usize = 0;
    /// The landing's fetch behind the compute queue.
    pub const LANDING: usize = 1;
    /// A queue behind the other one (`VICTORY_ASYNC_COMPUTE`), or the compute queue behind a fetch.
    pub const LANES: usize = 2;
    /// The host queue behind a fence of a lane.
    pub const LANE_FENCE: usize = 3;
    pub const NAMES: [&str; 4] = ["copy queue stage", "landing fetch", "queue behind queue", "lane fence"];
}

static WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A wait was queued at `site` of [`wait_site`].
pub(crate) fn wait_seen(site: usize) {
    if gaps_on() {
        WAITS[site].fetch_add(1, Ordering::Relaxed);
    }
}

impl Host {
    /// The CPU's side of the submission whose stamps `span_lists` gave out last (`VICTORY_CARD_GAPS=1`): the call of
    /// `ExecuteCommandLists` for its lists was entered at `enter` and it, with its signals, returned at `ret` (ticks
    /// of the PC's counter); `sync` is the call that sent its sync list: entered, returned, the slot of the plan's
    /// stamps, whether its bytes crossed on a copy queue.
    pub(super) fn span_called(&self, enter: u64, ret: u64, sync: Option<(u64, u64, usize, bool)>) {
        if !gaps_on() {
            return;
        }
        let mut made = SPANS_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(spans)) = made.as_mut() else {
            return;
        };
        let i = spans.given;
        spans.calls[i] = match sync {
            Some((sync_enter, sync_ret, slot, staged)) => Calls { enter, ret, sync_enter, sync_ret, slot: Some(slot), staged },
            None => Calls { enter, ret, ..Calls::default() },
        };
    }
}

/// Slots of stamps for the passes of plans ([`Host::pass_slot`]) before one is used again.
const PASS_SLOTS: usize = 4096;
/// Stamps of a slot: the sync list's begin, after its sends, after its hash passes; the compare list's begin and end;
/// and (with our own sends) after the copies of the sends, before their scatter and barriers.
const PASS_STAMPS: usize = 6;

/// The stamps of our own passes for copies in the card's memory
/// (`VICTORY_CARD_SPANS=1`): what the card spends on the sends up (copies and
/// the scatter of changed words), on the hash passes behind them, and on the
/// compare passes after a submission's lists (`Host::card_before`).
struct Passes {
    _heap: ID3D12QueryHeap,
    _back: ID3D12Resource,
    /// The mapped results, `PASS_STAMPS` a slot.
    data: usize,
    ticks_per_ms: f64,
    next: usize,
    /// Ticks of sends, hashes, compares, the copies of the sends alone, and the lists counted for each.
    ticks: [u64; 4],
    count: [u64; 4],
}

// SAFETY: free-threaded objects and a mapping only read behind a lock.
unsafe impl Send for Passes {}

static PASSES_MADE: Mutex<Option<Option<Passes>>> = Mutex::new(None);

/// Ticks between two stamps, if both were written.
fn between(a: u64, b: u64) -> Option<u64> {
    (a != 0 && b >= a).then(|| b - a)
}

impl Host {
    /// A slot of stamps for the plan being recorded, if asked for.
    pub(super) fn pass_slot(&self) -> Option<usize> {
        if !on() {
            return None;
        }
        let mut made = PASSES_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let passes = made
            .get_or_insert_with(|| {
                self.make_passes()
                    .inspect_err(|e| tracing::warn!(error = %e, "no stamps around our passes"))
                    .ok()
            })
            .as_mut()?;
        let slot = passes.next;
        passes.next = (slot + 1) % PASS_SLOTS;
        // SAFETY: inside the mapping; the slot's last plan was read long ago.
        unsafe { std::ptr::write_bytes((passes.data as *mut u64).add(slot * PASS_STAMPS), 0, PASS_STAMPS) };
        Some(slot)
    }

    /// Stamp number `k` of `slot`, at this point of `list`.
    ///
    /// # Safety
    /// An open list of ours.
    pub(super) unsafe fn pass_stamp(&self, list: &ID3D12GraphicsCommandList, slot: Option<usize>, k: usize) {
        let Some(slot) = slot else {
            return;
        };
        let made = PASSES_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(passes)) = made.as_ref() else {
            return;
        };
        let at = (slot * PASS_STAMPS + k) as u32;
        // SAFETY: the caller's; the heap and the buffer live as long as the process.
        unsafe {
            list.EndQuery(&passes._heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
            list.ResolveQueryData(&passes._heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &passes._back, u64::from(at) * 8);
        }
    }

    /// The plan that had `slot` has run: its stamps are added up.
    pub(super) fn pass_read(&self, slot: Option<usize>) {
        let Some(slot) = slot else {
            return;
        };
        let mut made = PASSES_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(passes)) = made.as_mut() else {
            return;
        };
        // SAFETY: inside the mapping; written by the card at whole words.
        let s: [u64; PASS_STAMPS] = unsafe {
            let at = (passes.data as *const u64).add(slot * PASS_STAMPS);
            std::array::from_fn(|i| at.add(i).read_volatile())
        };
        for (i, ticks) in [between(s[0], s[1]), between(s[1], s[2]), between(s[3], s[4]), between(s[0], s[5])]
            .into_iter()
            .enumerate()
        {
            if let Some(ticks) = ticks {
                passes.ticks[i] += ticks;
                passes.count[i] += 1;
            }
        }
    }

    fn make_passes(&self) -> windows::core::Result<Passes> {
        let device = &self.device;
        // SAFETY: plain object creation.
        unsafe {
            let n = PASS_SLOTS * PASS_STAMPS;
            let mut heap: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: n as u32, NodeMask: 0 },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let back = self.read_back_buffer(8 * n as u64).ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 8 * n);
            Ok(Passes {
                _heap: heap,
                _back: back,
                data: data as usize,
                ticks_per_ms: self.queue.GetTimestampFrequency()? as f64 / 1000.0,
                next: 0,
                ticks: [0; 4],
                count: [0; 4],
            })
        }
    }
}

/// What a list of a submission is, for [`Host::lap_lists`].
pub(super) mod lap {
    /// The stamp list of ours that opens the bracket of the submission.
    pub const FRONT: u8 = 0;
    /// The card steps list (constants copied on the card).
    pub const STEPS: u8 = 1;
    /// A title list's prelude (texture transitions and twin copies).
    pub const PRELUDE: u8 = 2;
    /// A title list of the drawing type.
    pub const TITLE: u8 = 3;
    /// A title list of the compute type.
    pub const TITLE_C: u8 = 4;
    /// The compare list behind the lists.
    pub const CHECK: u8 = 5;
    /// The stamp list that closes the bracket.
    pub const BEHIND: u8 = 6;
    /// Another stamp list of ours (the timeline's).
    pub const OTHER: u8 = 7;
    pub const KINDS: usize = 8;
    pub const NAMES: [&str; KINDS] = [
        "front stamp",
        "card steps lists",
        "preludes",
        "title lists (drawing type)",
        "title lists (compute type)",
        "compare lists",
        "back stamp",
        "timeline stamps",
    ];
}

/// Stamps of laps before one is used again: a submission uses one for each of its lists, and some thirty
/// submissions are in the air at most.
const LAP_SLOTS: usize = 4096;

/// One submission's laps: where its stamps are, what each list was, and whether it opened a later call of
/// `ExecuteCommandLists` (what the card did before it may be waiting for the call).
struct Pending {
    first: u64,
    kinds: Vec<u8>,
    /// Which list each is among those seen ([`label_of`]; 0: not a title list).
    labels: Vec<u32>,
    starts: Vec<bool>,
}

/// The stamps behind each list of the submissions (`VICTORY_CARD_SPANS=2`): what the card spends on each kind of
/// list inside the bracket of the stamps of [`Spans`], without making the card run the commands one by one.
/// The time of a list is the time from the stamp behind the list before it to the one behind it: whatever the
/// card waited for before the list is in it.
struct Laps {
    _allocator: ID3D12CommandAllocator,
    _heap: ID3D12QueryHeap,
    _back: ID3D12Resource,
    data: usize,
    lists: Vec<ID3D12CommandList>,
    ticks_per_ms: f64,
    /// The number of stamps given out so far.
    head: u64,
    pending: std::collections::VecDeque<Pending>,
    /// Ticks, lists and the longest list by kind; [0] the lists that follow another in their call, [1] those that
    /// open a later call.
    ticks: [[u64; 2]; lap::KINDS],
    count: [[u64; 2]; lap::KINDS],
    longest: [u64; lap::KINDS],
    /// Submissions read, their brackets' ticks (front stamp to back stamp), and the calls they were sent in.
    submissions: u64,
    bracket: u64,
    calls: u64,
    /// Ticks, lists and the longest list of each title list by what it binds ([`label_of`]).
    by_label: std::collections::HashMap<u32, (u64, u64, u64)>,
}

// SAFETY: free-threaded objects and a mapping only read behind a lock.
unsafe impl Send for Laps {}

static LAPS_MADE: Mutex<Option<Option<Laps>>> = Mutex::new(None);

impl Laps {
    /// The submissions that ran long ago: their stamps are read, added up, and cleared.
    fn read_old(&mut self) {
        while let Some(front) = self.pending.front() {
            let end = front.first + front.kinds.len() as u64;
            if self.head < end + (LAP_SLOTS / 2) as u64 {
                break;
            }
            let Some(p) = self.pending.pop_front() else {
                break;
            };
            // SAFETY: inside the mapping; written by the card at whole words.
            let s: Vec<u64> = (0..p.kinds.len())
                .map(|j| unsafe {
                    let w = (self.data as *mut u64).add((p.first as usize + j) % LAP_SLOTS);
                    let v = w.read_volatile();
                    w.write_volatile(0);
                    v
                })
                .collect();
            self.submissions += 1;
            self.calls += 1 + p.starts.iter().filter(|&&b| b).count() as u64;
            if let (Some(&a), Some(&b)) = (s.first(), s.last())
                && a != 0
                && b >= a
            {
                self.bracket += b - a;
            }
            for j in 1..s.len() {
                if s[j - 1] == 0 || s[j] < s[j - 1] {
                    continue;
                }
                let ticks = s[j] - s[j - 1];
                let (k, later) = (p.kinds[j] as usize % lap::KINDS, usize::from(p.starts[j]));
                self.ticks[k][later] += ticks;
                self.count[k][later] += 1;
                self.longest[k] = self.longest[k].max(ticks);
                if k == usize::from(lap::TITLE) || k == usize::from(lap::TITLE_C) {
                    let e = self.by_label.entry(p.labels.get(j).copied().unwrap_or(0)).or_insert((0, 0, 0));
                    e.0 += ticks;
                    e.1 += 1;
                    e.2 = e.2.max(ticks);
                }
            }
        }
    }
}

impl Host {
    /// With `VICTORY_CARD_SPANS=2`: a list of nothing but a timestamp goes behind each of `lists` (those of a
    /// submission about to be sent, `kinds` what each is), and `firsts`, where the runs begin, follow. `parts` are
    /// the runs that begin a later call of `ExecuteCommandLists`. The stamps are read some submissions later.
    pub(super) fn lap_lists(
        &self,
        lists: &mut Vec<Option<ID3D12CommandList>>,
        firsts: &mut [usize],
        kinds: &[u8],
        labels: &[u32],
        parts: &[usize],
    ) {
        if !laps_on() || kinds.len() != lists.len() || labels.len() != lists.len() || lists.is_empty() || lists.len() > LAP_SLOTS / 8 {
            return;
        }
        let mut made = LAPS_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(laps) = made
            .get_or_insert_with(|| {
                self.make_laps().inspect_err(|e| tracing::warn!(error = %e, "no stamps behind the lists")).ok()
            })
            .as_mut()
        else {
            return;
        };
        laps.read_old();
        let n = lists.len();
        let mut starts = vec![false; n];
        for &p in parts {
            if let Some(&f) = firsts.get(p)
                && f < n
                && f > 0
            {
                starts[f] = true;
            }
        }
        let first = laps.head;
        let mut with = Vec::with_capacity(2 * n);
        for (i, list) in lists.drain(..).enumerate() {
            with.push(list);
            with.push(Some(laps.lists[(first as usize + i) % LAP_SLOTS].clone()));
        }
        *lists = with;
        for f in firsts.iter_mut() {
            *f *= 2;
        }
        laps.head += n as u64;
        laps.pending.push_back(Pending { first, kinds: kinds.to_vec(), labels: labels.to_vec(), starts });
    }

    fn make_laps(&self) -> windows::core::Result<Laps> {
        let device = &self.device;
        // SAFETY: plain object creation; lists of one allocator recorded one after the other.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: LAP_SLOTS as u32, NodeMask: 0 },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let back = self.read_back_buffer(8 * LAP_SLOTS as u64).ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 8 * LAP_SLOTS);
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            crate::owners::allocator(&allocator);
            let mut lists = Vec::with_capacity(LAP_SLOTS);
            for i in 0..LAP_SLOTS as u32 {
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i, 1, &back, u64::from(i) * 8);
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Laps {
                _allocator: allocator,
                _heap: heap,
                _back: back,
                data: data as usize,
                lists,
                ticks_per_ms: self.queue.GetTimestampFrequency()? as f64 / 1000.0,
                head: 0,
                pending: Default::default(),
                ticks: Default::default(),
                count: Default::default(),
                longest: Default::default(),
                submissions: 0,
                bracket: 0,
                calls: 0,
                by_label: Default::default(),
            })
        }
    }
}

/// The GPU timestamps the title was given since the last frame-rate line:
/// how many, how often a later one was 1 ms or more after the one before
/// (written with another submission), and where the first few lie.
static STAMPED: Mutex<(u64, u64, u64, Vec<usize>)> = Mutex::new((0, 0, 0, Vec::new()));

/// The title's GPU timestamp at `at` was given the value `now` (ticks of 10
/// ns).
pub(crate) fn stamped(at: usize, now: u64) {
    if !on() {
        return;
    }
    let mut s = STAMPED.lock().unwrap_or_else(|e| e.into_inner());
    s.0 += 1;
    s.1 += u64::from(now.saturating_sub(s.2) > 100_000);
    s.2 = now;
    if s.3.len() < 64 && !s.3.contains(&at) {
        s.3.push(at);
        tracing::info!(address = format_args!("{at:#x}"), now, "a GPU timestamp of the title");
    }
}

/// The viewports' sizes seen (each said once): whether the title draws its
/// scene at sizes of its choice.
pub(crate) fn viewport(width: u32, height: u32) {
    if !on() || width < 1024 || height < 576 {
        return;
    }
    static SEEN: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 200 && !seen.contains(&(width, height)) {
        seen.push((width, height));
        tracing::info!(width, height, "a viewport of the title");
    }
}

/// The stretches of `v` as disjoint ones in order (what a queue was busy for, when its submissions overlap or touch).
fn merged(v: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = v.iter().copied().filter(|&(a, b)| b > a).collect();
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(v.len());
    for (a, b) in v {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// How long the two queues worked, and how long at the same moment, over the stretch both rings cover.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Overlap {
    /// The stretch (ms of the PC's counter) both queues have stamps for.
    window: f64,
    /// Submissions of each queue that ran in it.
    submissions: [usize; 2],
    /// Ms each queue was busy in it, and ms both were.
    busy: [f64; 2],
    both: f64,
}

/// The overlap of the stretches `a` (the drawing queue) and `b` (the compute queue), over the window both cover: from
/// the later of their first starts to the earlier of their last ends. `None` for a window under `least` ms or when one
/// queue has no stamps.
fn overlap(a: &[(f64, f64)], b: &[(f64, f64)], least: f64) -> Option<Overlap> {
    let (ma, mb) = (merged(a), merged(b));
    let (lo, hi) = (ma.first()?.0.max(mb.first()?.0), ma.last()?.1.min(mb.last()?.1));
    if hi - lo < least {
        return None;
    }
    let clip = |m: &[(f64, f64)]| -> Vec<(f64, f64)> {
        m.iter().filter_map(|&(x, y)| (y > lo && x < hi).then_some((x.max(lo), y.min(hi)))).collect()
    };
    let (ca, cb) = (clip(&ma[..]), clip(&mb[..]));
    let sum = |m: &[(f64, f64)]| m.iter().map(|&(x, y)| y - x).sum::<f64>();
    let (mut both, mut i, mut j) = (0.0, 0, 0);
    while i < ca.len() && j < cb.len() {
        let (from, to) = (ca[i].0.max(cb[j].0), ca[i].1.min(cb[j].1));
        if to > from {
            both += to - from;
        }
        if ca[i].1 < cb[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    let count = |v: &[(f64, f64)]| v.iter().filter(|&&(x, y)| y > lo && x < hi).count();
    Some(Overlap { window: hi - lo, submissions: [count(a), count(b)], busy: [sum(&ca[..]), sum(&cb[..])], both })
}

/// The line of what the two queues' stamps say together (`VICTORY_CARD_SPANS=1` with `VICTORY_ASYNC_COMPUTE=2`).
fn overlap_line() {
    let mut one = SPANS_MADE.lock().unwrap_or_else(|e| e.into_inner());
    let mut two = SPANS_C_MADE.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(Some(a)), Some(Some(b))) = (one.as_mut(), two.as_mut()) else {
        return;
    };
    let Some(o) = overlap(&a.intervals_ms(), &b.intervals_ms(), 100.0) else {
        return;
    };
    let per100 = |ms: f64| ms * 100.0 / o.window;
    tracing::info!(
        "the card's two queues by their stamps (VICTORY_CARD_SPANS=1, VICTORY_ASYNC_COMPUTE=2), over the last {:.0} ms, per 100 ms: the drawing queue's submissions {:.1} ms ({} stamped), the compute queue's {:.1} ms ({}), both at once {:.1} ms; {:.0} % of the compute queue's busy time ran beside the drawing queue's, {:.0} % of the drawing queue's beside the compute queue's",
        o.window,
        per100(o.busy[0]),
        o.submissions[0],
        per100(o.busy[1]),
        o.submissions[1],
        per100(o.both),
        if o.busy[1] > 0.0 { 100.0 * o.both / o.busy[1] } else { 0.0 },
        if o.busy[0] > 0.0 { 100.0 * o.both / o.busy[0] } else { 0.0 }
    );
}

/// For the frame-rate line: what the stamps read since the last one say, per
/// frame (they are of some [`SPANS`] submissions ago).
pub(super) fn line(frames: f64) {
    if on() {
        overlap_line();
    }
    timed_lists_line(frames);
    {
        let mut s = STAMPED.lock().unwrap_or_else(|e| e.into_inner());
        if s.0 > 0 {
            tracing::info!(
                "GPU timestamps the title asked for per frame: {:.1}, in {:.1} groups written at one time",
                s.0 as f64 / frames,
                s.1 as f64 / frames
            );
        }
        (s.0, s.1) = (0, 0);
    }
    {
        let mut made = PASSES_MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(p)) = made.as_mut() {
            let ms = |i: usize| p.ticks[i] as f64 / p.ticks_per_ms / frames;
            let n = |i: usize| p.count[i] as f64 / frames;
            tracing::info!(
                "our passes on the card per frame (VICTORY_CARD_SPANS=1, by its stamps): sends up (copies and the scatter of changed words) {:.2} ms in {:.1} lists (the copies alone {:.2} ms in {:.1}), hash passes {:.2} ms in {:.1} lists, compare passes {:.2} ms in {:.1} lists",
                ms(0),
                n(0),
                ms(3),
                n(3),
                ms(1),
                n(1),
                ms(2),
                n(2)
            );
            (p.ticks, p.count) = ([0; 4], [0; 4]);
        }
    }
    if on() {
        let counts = super::ours::take();
        let all: u64 = counts.iter().map(|c| c.1).sum();
        let by = counts.iter().map(|(name, n)| format!("{name} {:.0}", *n as f64 / frames)).collect::<Vec<_>>().join(", ");
        tracing::info!(
            "full waits of OUR recording per frame (each drains the queue; the title's own are on the line of waits for every earlier shader write): {:.0} in all: {by}",
            all as f64 / frames
        );
    }
    {
        let mut made = LAPS_MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(l)) = made.as_mut() {
            l.read_old();
            let ms = |t: u64| t as f64 / l.ticks_per_ms / frames;
            let n = |c: u64| c as f64 / frames;
            let part = |k: u8| {
                let k = k as usize;
                let (t, c) = (l.ticks[k][0] + l.ticks[k][1], l.count[k][0] + l.count[k][1]);
                format!(
                    "{} {:.2} ms in {:.1} (longest {:.2} ms, {:.1} us each; the first of a later call: {:.2} ms in {:.1})",
                    lap::NAMES[k],
                    ms(t),
                    n(c),
                    l.longest[k] as f64 / l.ticks_per_ms,
                    if c > 0 { t as f64 * 1000.0 / l.ticks_per_ms / c as f64 } else { 0.0 },
                    ms(l.ticks[k][1]),
                    n(l.count[k][1])
                )
            };
            let total: u64 = (0..lap::KINDS).map(|k| l.ticks[k][0] + l.ticks[k][1]).sum();
            tracing::info!(
                "the card's time by kind of list per frame (VICTORY_CARD_SPANS=2, a stamp behind each list; {:.1} submissions in {:.1} calls of ExecuteCommandLists; the bracket from the front stamp to the back stamp {:.2} ms, the lists in it add up to {:.2} ms): {}; {}; {}; {}; {}; {}",
                n(l.submissions),
                n(l.calls),
                ms(l.bracket),
                ms(total),
                part(lap::STEPS),
                part(lap::PRELUDE),
                part(lap::TITLE),
                part(lap::TITLE_C),
                part(lap::CHECK),
                part(lap::OTHER)
            );
            l.ticks = Default::default();
            l.count = Default::default();
            l.longest = Default::default();
            (l.submissions, l.bracket, l.calls) = (0, 0, 0);
            let rows: Vec<(u32, f64, u64, f64)> = l
                .by_label
                .drain()
                .map(|(label, (t, c, m))| (label, t as f64 / l.ticks_per_ms, c, m as f64 / l.ticks_per_ms))
                .collect();
            if let Some(text) = top_lists_text("by the laps, untimed (VICTORY_CARD_SPANS=2)", rows, frames, TOP_LISTS) {
                tracing::info!("{text}");
            }
        }
    }
    let mut made = SPANS_MADE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(spans)) = made.as_mut() else {
        return;
    };
    let last = spans.sums.last;
    let s = std::mem::replace(&mut spans.sums, Sums { last, ..Sums::default() });
    let ms = |ticks: u64| ticks as f64 / spans.ticks_per_ms / frames;
    tracing::info!(
        "the card's own stamps per frame: {:.1} submissions, working {:.1} ms, idle between them {:.1} ms, the longest {:.1} ms",
        s.count as f64 / frames,
        ms(s.busy),
        ms(s.between),
        s.longest as f64 / spans.ticks_per_ms
    );
    if gaps_on() {
        spans.gap_line(frames);
    }
}

/// The title lists the top-lists lines name.
const TOP_LISTS: usize = 12;

/// Most lists named; a list past it is the label 0.
const LABELS_MOST: usize = 8192;

/// Whether the title lists are labelled (the laps are on).
pub(super) fn laps_wanted() -> bool {
    laps_on()
}

/// What a list's pipelines are called together: FNV-1a over their names in order (the set is ordered, so the
/// same pipelines make the same number in every process).
fn names_hash(names: &std::collections::BTreeSet<String>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for name in names {
        for b in name.bytes().chain(std::iter::once(0xff)) {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[derive(Default)]
struct Labels {
    by_hash: std::collections::HashMap<u64, u32>,
    /// By label minus one: the hash, how many pipelines the list binds, the first's name.
    names: Vec<(u64, usize, String)>,
}

static LABELS: Mutex<Option<Labels>> = Mutex::new(None);

/// The label of a list that binds `names`: 1 and up, the same for the same pipelines; 0 when too many are known.
pub(super) fn label_of(names: &std::collections::BTreeSet<String>) -> u32 {
    let hash = names_hash(names);
    let mut made = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    let labels = made.get_or_insert_with(Labels::default);
    if let Some(&label) = labels.by_hash.get(&hash) {
        return label;
    }
    if labels.names.len() >= LABELS_MOST {
        return 0;
    }
    labels.names.push((hash, names.len(), names.iter().next().cloned().unwrap_or_default()));
    let label = labels.names.len() as u32;
    labels.by_hash.insert(hash, label);
    label
}

/// What a label is called in a line: the hash of its pipelines (the key to join an untimed run's lines with a timed
/// one's), how many it binds and the first's name.
fn label_text(label: u32) -> String {
    let made = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    match label.checked_sub(1).and_then(|i| made.as_ref().and_then(|l| l.names.get(i as usize))) {
        Some((hash, count, first)) => format!("list {hash:016x} ({count} pipelines, the first {first})"),
        None => "lists not named".to_owned(),
    }
}

/// Title lists timed one by one (`VICTORY_GPU_TIMING=1`): by label, the sum of their commands' milliseconds, the lists
/// and the longest.
static TIMED_LISTS: Mutex<Option<std::collections::HashMap<u32, (f64, u64, f64)>>> = Mutex::new(None);

/// A title list's commands, timed alone, took `ms` in all.
pub(super) fn timed_list(label: u32, ms: f64) {
    let mut made = TIMED_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let e = made.get_or_insert_with(Default::default).entry(label).or_insert((0.0, 0, 0.0));
    e.0 += ms;
    e.1 += 1;
    e.2 = e.2.max(ms);
}

fn timed_lists_line(frames: f64) {
    let rows: Vec<(u32, f64, u64, f64)> = {
        let mut made = TIMED_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_mut() {
            Some(m) => m.drain().map(|(label, (ms, n, longest))| (label, ms, n, longest)).collect(),
            None => return,
        }
    };
    if let Some(text) = top_lists_text("by their commands timed one by one (VICTORY_GPU_TIMING=1)", rows, frames, TOP_LISTS) {
        tracing::info!("{text}");
    }
}

/// The text of the line for the lists that took most: `rows` are (label, milliseconds in all, lists, the longest in
/// milliseconds) over `frames` frames. Nothing when there are none.
fn top_lists_text(what: &str, mut rows: Vec<(u32, f64, u64, f64)>, frames: f64, most: usize) -> Option<String> {
    if rows.is_empty() || frames <= 0.0 {
        return None;
    }
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let all: f64 = rows.iter().map(|r| r.1).sum();
    let kinds = rows.len();
    let top: f64 = rows.iter().take(most).map(|r| r.1).sum();
    let named: Vec<String> = rows
        .iter()
        .take(most)
        .map(|&(label, ms, n, longest)| {
            format!(
                "{} {:.2} ms in {:.1} ({:.0} us each, the longest {:.2} ms)",
                label_text(label),
                ms / frames,
                n as f64 / frames,
                if n > 0 { ms * 1e3 / n as f64 } else { 0.0 },
                longest
            )
        })
        .collect();
    Some(format!(
        "title lists that took most per frame {what}: the {} of {kinds} kinds of list that took most add up to {:.2} of {:.2} ms: {}",
        named.len(),
        top / frames,
        all / frames,
        named.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::{Clock, Gaps, Sums, between, label_of, merged, names_hash, overlap, split_stretch, top_lists_text};

    #[test]
    fn stretches_that_touch_or_overlap_are_one() {
        assert_eq!(merged(&[(5.0, 8.0), (0.0, 2.0), (1.0, 3.0), (3.0, 4.0), (9.0, 9.0), (7.0, 6.0)]), vec![(0.0, 4.0), (5.0, 8.0)]);
        assert!(merged(&[]).is_empty());
    }

    #[test]
    fn two_queues_overlap_by_what_they_have_in_common() {
        let draw = [(0.0, 50.0), (60.0, 100.0), (110.0, 200.0)];
        let comp = [(40.0, 70.0), (95.0, 120.0)];
        // Window: from the later first start (40) to the earlier last end (120).
        let o = overlap(&draw, &comp, 0.0).unwrap();
        assert_eq!(o.window, 80.0);
        // Drawing 40..50, 60..100, 110..120 = 10 + 40 + 10; compute 40..70, 95..120 = 30 + 25.
        assert_eq!((o.busy[0], o.busy[1]), (60.0, 55.0));
        // Both: 40..50, 60..70, 95..100, 110..120 = 10 + 10 + 5 + 10.
        assert_eq!(o.both, 35.0);
        assert_eq!(o.submissions, [3, 2]);
        // The same the other way round: only the stretch in common counts, and a queue alone overlaps nothing.
        let o = overlap(&comp, &draw, 0.0).unwrap();
        assert_eq!((o.busy, o.both), ([55.0, 60.0], 35.0));
        let alone = overlap(&[(0.0, 10.0), (20.0, 30.0)], &[(10.0, 20.0), (30.0, 40.0)], 0.0).unwrap();
        assert_eq!((alone.window, alone.busy, alone.both), (20.0, [10.0, 10.0], 0.0));
    }

    #[test]
    fn no_overlap_is_told_for_a_short_window_or_a_queue_without_stamps() {
        assert_eq!(overlap(&[(0.0, 50.0)], &[(40.0, 90.0)], 100.0), None);
        assert_eq!(overlap(&[(0.0, 500.0)], &[], 0.0), None);
        assert_eq!(overlap(&[], &[(0.0, 500.0)], 0.0), None);
        // The compute queue ran entirely inside one drawing stretch: all of it is beside the drawing queue.
        let o = overlap(&[(0.0, 1000.0)], &[(100.0, 200.0), (300.0, 400.0)], 0.0).unwrap();
        assert_eq!((o.window, o.busy[1], o.both), (300.0, 200.0, 200.0));
    }

    #[test]
    fn a_stretch_is_told_apart_by_the_call_that_ended_it() {
        // The CPU had not entered the call when the card ran out: all of it is the CPU's.
        assert_eq!(split_stretch(100.0, 200.0, 250.0, 260.0), (100.0, 0.0, 0.0));
        // Entered before the card ran out, back after: the card waited inside the call.
        assert_eq!(split_stretch(100.0, 200.0, 50.0, 300.0), (0.0, 100.0, 0.0));
        // Entered inside the stretch, back inside it: three parts.
        assert_eq!(split_stretch(100.0, 200.0, 120.0, 150.0), (20.0, 30.0, 50.0));
        // Back before the card ran out: the work was handed over and the card did not begin it.
        assert_eq!(split_stretch(100.0, 200.0, 10.0, 20.0), (0.0, 0.0, 100.0));
        // A return stamp before the entry (clock noise) does not make a negative part.
        let (a, b, c) = split_stretch(100.0, 200.0, 150.0, 140.0);
        assert!(a >= 0.0 && b >= 0.0 && c >= 0.0);
        assert!((a + b + c - 100.0).abs() < 1e-9);
    }

    #[test]
    fn stretches_add_up_to_the_gap() {
        let mut g = Gaps::default();
        g.stretch((0.0, 1000.0), 400, 600, false, 100.0);
        g.stretch((2000.0, 2300.0), 0, 10, true, 100.0);
        g.stretch((5.0, 5.0), 0, 0, false, 100.0);
        assert!((g.nothing + g.in_call + g.handed - 1300.0).abs() < 1e-9);
        assert_eq!((g.nothing, g.in_call, g.handed), (400.0, 200.0, 700.0));
        assert_eq!((g.handed_staged, g.long, g.longest), (300.0, 2, 400.0));
    }

    #[test]
    fn the_cards_clock_is_the_pcs_by_the_rate_between_calibrations() {
        // Nominal: 1 GHz card, 10 MHz counter.
        let mut c = Clock { card0: 1_000, pc0: 500, card: 1_000, pc: 500, reads: 0, card_frequency: 1e9, pc_frequency: 1e7 };
        assert!((c.pc(1_000 + 1_000_000) - (500.0 + 10_000.0)).abs() < 1e-6);
        // Three seconds on, the card's clock ran a part in a thousand slow: the measured rate wins.
        c.card = c.card0 + 2_997_000_000;
        c.pc = c.pc0 + 30_000_000;
        assert!((c.rate() - 30_000_000.0 / 2_997_000_000.0).abs() < 1e-12);
        assert!((c.pc(c.card) - c.pc as f64).abs() < 1e-6);
    }

    #[test]
    fn submissions_add_up_without_counting_anything_twice() {
        let mut s = Sums::default();
        s.add(100, 150);
        s.add(140, 200); // began before the last one ended
        s.add(260, 270);
        assert_eq!((s.count, s.busy, s.between, s.longest, s.last), (3, 110, 60, 50, 270));
        // Never written, or nonsense: nothing.
        s.add(0, 0);
        s.add(300, 290);
        assert_eq!(s.count, 3);
        // Whole inside the last one.
        s.add(265, 268);
        assert_eq!((s.count, s.busy, s.between), (4, 110, 60));
    }

    #[test]
    fn pass_stamps_count_only_when_both_were_written() {
        assert_eq!(between(100, 150), Some(50));
        assert_eq!(between(0, 150), None);
        assert_eq!(between(150, 100), None);
        assert_eq!(between(100, 100), Some(0));
    }

    fn set(names: &[&str]) -> std::collections::BTreeSet<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn a_list_is_named_by_its_pipelines_whatever_the_order_they_were_met_in() {
        assert_eq!(names_hash(&set(&["b", "a"])), names_hash(&set(&["a", "b"])));
        assert_ne!(names_hash(&set(&["a", "b"])), names_hash(&set(&["ab"])));
        assert_ne!(names_hash(&set(&["a"])), names_hash(&set(&[])));
        let one = label_of(&set(&["gpu5-label-test-a", "gpu5-label-test-b"]));
        let again = label_of(&set(&["gpu5-label-test-b", "gpu5-label-test-a"]));
        let other = label_of(&set(&["gpu5-label-test-c"]));
        assert!(one > 0 && other > 0);
        assert_eq!(one, again);
        assert_ne!(one, other);
    }

    #[test]
    fn the_lists_that_took_most_are_told_largest_first_with_the_whole_beside_them() {
        let a = label_of(&set(&["gpu5-top-test-a"]));
        let b = label_of(&set(&["gpu5-top-test-b"]));
        let c = label_of(&set(&["gpu5-top-test-c"]));
        // Over 2 frames: a 40 ms in 4 lists, b 10 ms in 2, c 2 ms in 2.
        let rows = vec![(b, 10.0, 2, 6.0), (a, 40.0, 4, 15.0), (c, 2.0, 2, 1.5)];
        let text = top_lists_text("test", rows, 2.0, 2).expect("a line");
        assert!(text.contains("the 2 of 3 kinds of list that took most add up to 25.00 of 26.00 ms"), "{text}");
        let (first, second) = (text.find("gpu5-top-test-a").expect("a named"), text.find("gpu5-top-test-b").expect("b named"));
        assert!(first < second, "{text}");
        assert!(!text.contains("gpu5-top-test-c"), "{text}");
        assert!(text.contains("20.00 ms in 2.0 (10000 us each, the longest 15.00 ms)"), "{text}");
        assert!(top_lists_text("test", Vec::new(), 2.0, 2).is_none());
        assert!(top_lists_text("test", vec![(a, 1.0, 1, 1.0)], 0.0, 2).is_none());
    }
}

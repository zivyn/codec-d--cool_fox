//! The arithmetic of the critical-path trace (`VICTORY_CRIT`): which field of a frame's record is what, how a record
//! becomes a row of milliseconds, which side bound the frame, and the summary line. Nothing here reads a clock or
//! touches the process, so every rule is tested on synthetic frames.
//!
//! The pipeline it describes: the title builds frame N and calls Present N; that call returns
//! when the lane (`victory-submit`) has finished its Present N-1 (`VICTORY_SUBMIT_FRAMES`, 1), so the title is at most
//! one frame ahead of the lane. The lane prepares and sends the submissions, the card runs them, and the lane's
//! Present job copies to the back buffer and calls the swap chain. Hence the frame period (Present N returns after
//! Present N-1 returned) is `max(title's own time, lane's cycle)`; the side that is not the longer waits (the title at
//! the present, the lane idle), and the waits of the longer side name what it waits for.

// (Fields and names that only the tests and the readers of the files use.)
#![allow(dead_code)]

/// Number of kinds of wait the lane counts (`host::waits::Wait`).
pub const WAIT_KINDS: usize = 23;
/// Groups the lane's waits are put in.
pub const GROUPS: usize = 11;
pub const G_CARD: usize = 0;
pub const G_LANDING: usize = 1;
pub const G_HEAPS: usize = 2;
pub const G_KEPT: usize = 3;
pub const G_STAGE_A: usize = 4;
pub const G_TITLE_LOCKS: usize = 5;
pub const G_DISPLAY: usize = 6;
pub const G_OTHER: usize = 7;
pub const G_IDLE_TITLE: usize = 8;
pub const G_IDLE_TRANSLATE: usize = 9;
pub const G_IDLE_GATE: usize = 10;

pub const GROUP_NAMES: [&str; GROUPS] = [
    "card",
    "landing",
    "heaps",
    "kept",
    "stage_a",
    "title_locks",
    "display",
    "other",
    "idle_title",
    "idle_translate",
    "idle_gate",
];

/// The phases of the lane's work that are stamped (`crit::phase`): where in a frame the lane's own time goes. Each is the
/// time between its stamps with the phases nested in it taken out (a phase that calls another does not count it twice),
/// so the phases of a frame add up to the lane's time in jobs and steps.
pub const PHASES: usize = 47;
pub mod p {
    /// The lane's choosing of the entry to do (the heads of the queues, what follows it that goes along, the look ahead).
    pub const STEP: usize = 0;
    /// A job's own time outside the phases below (the glue of a submission, a signal, a fence set, a wait that is met).
    pub const JOB: usize = 1;
    /// Before a submission is prepared: the joins of stage A, the cut of a submission in two.
    pub const EXEC: usize = 2;
    /// The submission lock, the joins of the helper threads, what stage A prepared, the asking begun beside.
    pub const LOCK: usize = 3;
    /// The steps given to the card (planning), the early offer.
    pub const PLAN: usize = 4;
    /// Waiting for the flights the submission reads from, and the heap sync begun.
    pub const FLIGHTS: usize = 5;
    /// The sweep (and the settle that makes room for it).
    pub const SWEEP: usize = 6;
    /// Gathering what to ask the write watch about.
    pub const GATHER: usize = 7;
    /// Asking the write watch.
    pub const ASK: usize = 8;
    /// Title bytes under flights' writes (stale ranges, settling for them).
    pub const STALE: usize = 9;
    /// The refreshes of copies ahead of writes.
    pub const AHEAD: usize = 10;
    /// The lists' steps (`run_deferred`) and the fills.
    pub const STEPS: usize = 11;
    /// The last refreshes (the batch's flush, the asking's end).
    pub const FLUSH: usize = 12;
    /// The snapshots of ranges shaders may write.
    pub const SNAP: usize = 13;
    /// The join of the refreshes begun before the steps.
    pub const EARLY: usize = 14;
    /// The copies in the card's memory: what changed goes up ahead of the lists.
    pub const CARD: usize = 15;
    /// The heaps' records (the join of the heap-sync thread) and the slots that waited for a texture.
    pub const HEAPS: usize = 16;
    /// `ExecuteCommandLists`, the signal and the card's clock.
    pub const SEND: usize = 17;
    /// What is noted in the air after the send, the line of flights, the settle it asks for.
    pub const NOTE: usize = 18;
    /// A settle of flights (the wait for the card's fence, the copy-back, what the flights left to do).
    pub const SETTLE: usize = 19;
    /// The landed lists reset and given back.
    pub const LAND: usize = 20;
    /// The present job before its copy is sent: the planes composed, the copy recorded and closed.
    pub const PRESENT_PREP: usize = 21;
    /// The present's copy sent (its own submission's phases are inside it).
    pub const PRESENT_SEND: usize = 22;
    /// Streamline's markers, constants and tags before the swap chain's call.
    pub const PRESENT_SL: usize = 23;
    /// The swap chain's `Present`.
    pub const PRESENT_SC: usize = 24;
    /// What follows the call: the returned and ended markers.
    pub const PRESENT_AFTER: usize = 25;
    /// The frame meter: the caption and, every second, the lines of statistics.
    pub const PRESENT_METER: usize = 26;
    /// Inside the sweep (every 1.5 s at most): the memory status and pressure, the pool's room and spare chunks, the
    /// pipeline library's trim, the copies, textures and resources let go, the resource pool's compaction.
    pub const SWEEP_MEMORY: usize = 27;
    pub const SWEEP_POOL: usize = 28;
    pub const SWEEP_LIBRARY: usize = 29;
    pub const SWEEP_SHADOW: usize = 30;
    pub const SWEEP_TEXTURE: usize = 31;
    pub const SWEEP_RESOURCE: usize = 32;
    /// The trace's own collector (`crit::line`, said with the frame meter's lines: the cost of the tracing itself, inside
    /// the meter's phase on the lane).
    pub const CRIT_LINE: usize = 33;
    /// The lane's joins with the kept threads, by the place that gave them the work (`host::waits::Site`): the time the
    /// lane spent at each with the jobs it took itself, and the part of it that was a wait (`lpw_`). They are inside the
    /// phase that called them, which loses that time.
    /// The refreshes in front of the steps.
    pub const KEPT_FRONT: usize = 34;
    /// The refreshes of the copies shaders are given, ahead of the steps.
    pub const KEPT_AHEAD: usize = 35;
    /// The flush of the pending refreshes at a title copy (the range it writes is known).
    pub const KEPT_FLUSH_COPY: usize = 36;
    /// The flush at a step of ours that writes title memory (no range).
    pub const KEPT_FLUSH_RUN: usize = 37;
    /// The other flushes (the end of a submission's steps, the batch's own).
    pub const KEPT_FLUSH_END: usize = 38;
    /// What goes up to the card, taken out of the copies' CPU sides (`send::take`).
    pub const KEPT_SEND: usize = 39;
    /// The slots of the steps done on the card.
    pub const KEPT_CARD: usize = 40;
    /// The title's bytes put in under flights' writes.
    pub const KEPT_STALE: usize = 41;
    /// The snapshots of ranges shaders may write.
    pub const KEPT_SNAP: usize = 42;
    /// Inside the copies in the card's memory (`CARD`, which keeps what is left): what shaders may write through views
    /// they pick, the ranges the lists declare and the big ranges looked at in turn (`picked::declare`, `declared_writes`,
    /// `wide`).
    pub const CARD_DECLARE: usize = 43;
    /// Inside it too: the flight registered with what it will say of who writes what (`plan::backs_and_writes`) and the
    /// copies the next submission's refreshes leave out.
    pub const CARD_PENDING: usize = 44;
    /// Inside it too: `card_before`, the bytes taken out of the copies, the card's copies recorded and the list that brings
    /// the copies in the card's memory up to date.
    pub const CARD_BEFORE: usize = 45;
    /// Inside the plan (`PLAN`, which keeps what is left: the route, the barrier of the ordered sender, the heaps' round):
    /// the steps given to the card (`card_steps`).
    pub const PLAN_STEPS: usize = 46;
}

/// The names of the phases, for the columns (`lp_<name>_us`, `lpw_<name>_us`) and the summary line.
pub const PHASE_NAMES: [&str; PHASES] = [
    "step",
    "job",
    "exec",
    "lock",
    "plan",
    "flights",
    "sweep",
    "gather",
    "ask",
    "stale",
    "ahead",
    "steps",
    "flush",
    "snap",
    "early",
    "card",
    "heaps",
    "send",
    "note",
    "settle",
    "land",
    "present_prep",
    "present_send",
    "present_sl",
    "present_sc",
    "present_after",
    "present_meter",
    "sweep_memory",
    "sweep_pool",
    "sweep_library",
    "sweep_shadow",
    "sweep_texture",
    "sweep_resource",
    "crit_line",
    "kept_front",
    "kept_ahead",
    "kept_flush_copy",
    "kept_flush_run",
    "kept_flush_end",
    "kept_send",
    "kept_card",
    "kept_stale",
    "kept_snap",
    "card_declare",
    "card_pending",
    "card_before",
    "plan_steps",
];

/// The first idle kind of `host::waits::Wait`.
const IDLE_FROM: usize = 20;

/// The group of a wait of `kind` (the index of `host::waits::Wait`) for `who` (the index of `host::waits::Who`: card 0,
/// relay 1, title 2, heap-sync 3, kept 4, stage A 5, translators 6, display 7, other 8). The idle kinds are groups of
/// their own: the lane has nothing to do then, and who it stands idle for is the critical one at that moment.
pub fn group(kind: usize, who: usize) -> usize {
    if kind >= IDLE_FROM {
        return match kind - IDLE_FROM {
            0 => G_IDLE_TITLE,
            1 => G_IDLE_TRANSLATE,
            _ => G_IDLE_GATE,
        };
    }
    match who {
        0 => G_CARD,
        1 => G_LANDING,
        2 => G_TITLE_LOCKS,
        3 => G_HEAPS,
        4 => G_KEPT,
        5 => G_STAGE_A,
        7 => G_DISPLAY,
        _ => G_OTHER,
    }
}

/// What a field of a frame's record holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unit {
    /// A moment (performance-counter ticks; 0: not set).
    Stamp,
    /// A time span (ticks).
    Span,
    /// A count, or processor cycles.
    Count,
}

/// Indices of a frame's record. All values are `u64`: stamps and spans in performance-counter ticks.
pub mod f {
    /// The title's Present call (entry), and its return.
    pub const T_CALL: usize = 0;
    pub const T_RET: usize = 1;
    /// The first title submission call of the frame (entry) and the last one's return.
    pub const T_FIRST_SUBMIT: usize = 2;
    pub const T_LAST_SUBMIT: usize = 3;
    /// Title time blocked in our code: at the present (waiting for the lane), for room in the line, in a drain, in
    /// the frame-event sleeps (the title's pacing).
    pub const W_PRESENT: usize = 4;
    pub const W_ROOM: usize = 5;
    pub const W_DRAIN: usize = 6;
    pub const W_PACE: usize = 7;
    /// The present thread's blocking waits by the call: objects, addresses, condition variables, sleeps.
    pub const PT_WAIT_OBJ: usize = 8;
    pub const PT_WAIT_ADDR: usize = 9;
    pub const PT_WAIT_COND: usize = 10;
    pub const PT_WAIT_SLEEP: usize = 11;
    /// All title threads' blocking waits added.
    pub const TA_WAIT: usize = 12;
    /// The present thread's processor cycles when it called Present.
    pub const PT_CYC: usize = 13;
    /// Title submission calls.
    pub const SUBMITS: usize = 14;
    /// Recordings made, finished; the last finish; the translators' time; the sum and longest of the time from
    /// a recording's making to its finish.
    pub const TR_CREATED: usize = 15;
    pub const TR_DONE: usize = 16;
    pub const TR_DONE_LAST: usize = 17;
    pub const TR_WORK: usize = 18;
    pub const TR_LAT_SUM: usize = 19;
    pub const TR_LAT_MAX: usize = 20;
    /// The lane: its first job of the frame, its Present job's start and end, the time of its jobs, their number.
    pub const L_FIRST: usize = 21;
    pub const L_PRES_START: usize = 22;
    pub const L_PRES_END: usize = 23;
    pub const L_BUSY: usize = 24;
    pub const L_JOBS: usize = 25;
    /// Inside the host's present: the copy to the back buffer sent, the swap chain's Present called and returned.
    pub const H_COPY_SENT: usize = 26;
    pub const H_SC_CALL: usize = 27;
    pub const H_SC_RET: usize = 28;
    /// The process's cycles at the end of the lane's Present job.
    pub const P_CYC: usize = 29;
    /// The card: first and last send of the frame, sends, the last one's completion, the time the card was busy with
    /// them and the time it stood with nothing queued before them.
    pub const G_FIRST_SEND: usize = 30;
    pub const G_LAST_SEND: usize = 31;
    pub const G_SENDS: usize = 32;
    pub const G_DONE_LAST: usize = 33;
    pub const G_BUSY: usize = 34;
    pub const G_GAP: usize = 35;
    /// The lane's waits of the frame by group, then by kind.
    pub const LW_GROUP: usize = 36;
    pub const LW_KIND: usize = LW_GROUP + super::GROUPS;
    /// The lane's own phases of the frame (`super::PHASE_NAMES`): the time each took with the phases inside it left
    /// out, then the part of that time the lane stood waiting (`host::waits`).
    pub const LP_SELF: usize = LW_KIND + super::WAIT_KINDS;
    pub const LP_WAIT: usize = LP_SELF + super::PHASES;
    pub const NF: usize = LP_WAIT + super::PHASES;
}

use f::*;

/// The unit of each field.
pub const fn unit(i: usize) -> Unit {
    match i {
        T_CALL | T_RET | T_FIRST_SUBMIT | T_LAST_SUBMIT | TR_DONE_LAST | L_FIRST | L_PRES_START
        | L_PRES_END | H_COPY_SENT | H_SC_CALL | H_SC_RET | G_FIRST_SEND | G_LAST_SEND
        | G_DONE_LAST => Unit::Stamp,
        W_PRESENT | W_ROOM | W_DRAIN | W_PACE | PT_WAIT_OBJ | PT_WAIT_ADDR | PT_WAIT_COND
        | PT_WAIT_SLEEP | TA_WAIT | TR_WORK | TR_LAT_SUM | TR_LAT_MAX | L_BUSY | G_BUSY | G_GAP => {
            Unit::Span
        }
        _ if i >= LW_GROUP => Unit::Span,
        _ => Unit::Count,
    }
}

const FIXED_NAMES: [&str; LW_GROUP] = [
    "t_call",
    "t_ret",
    "t_first_submit",
    "t_last_submit",
    "w_present",
    "w_room",
    "w_drain",
    "w_pace",
    "pt_wait_obj",
    "pt_wait_addr",
    "pt_wait_cond",
    "pt_wait_sleep",
    "ta_wait",
    "pt_cyc",
    "submits",
    "tr_created",
    "tr_done",
    "tr_done_last",
    "tr_work",
    "tr_lat_sum",
    "tr_lat_max",
    "l_first",
    "l_pres_start",
    "l_pres_end",
    "l_busy",
    "l_jobs",
    "h_copy_sent",
    "h_sc_call",
    "h_sc_ret",
    "p_cyc",
    "g_first_send",
    "g_last_send",
    "g_sends",
    "g_done_last",
    "g_busy",
    "g_gap",
];

/// Names of the lane's wait kinds, for the columns (`host::waits::Wait` in order).
pub const KIND_NAMES: [&str; WAIT_KINDS] = [
    "hold",
    "journal",
    "guards",
    "copy_locks",
    "join_refresh",
    "join_under",
    "join_snapshots",
    "join_other",
    "flights",
    "heaps",
    "flights_value",
    "flights_stale",
    "flights_read",
    "flights_most",
    "flights_fence",
    "pool_turn",
    "submit_lock",
    "stage_a",
    "card_fence",
    "present_path",
    "idle_title",
    "idle_translate",
    "idle_gate",
];

/// The header of a frame file: the number, the wall clock of the title's present return (ms since 1970), then every field
/// (stamps in microseconds since the trace began, spans in microseconds; counts and cycles as they are).
pub fn header() -> String {
    let mut h = String::from("n,epoch_ms");
    for name in FIXED_NAMES {
        h.push(',');
        h.push_str(name);
        match unit_of_name(name) {
            Unit::Count => {}
            _ => h.push_str("_us"),
        }
    }
    for g in GROUP_NAMES {
        h.push_str(",lw_");
        h.push_str(g);
        h.push_str("_us");
    }
    for k in KIND_NAMES {
        h.push_str(",lk_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PHASE_NAMES {
        h.push_str(",lp_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PHASE_NAMES {
        h.push_str(",lpw_");
        h.push_str(k);
        h.push_str("_us");
    }
    h
}

fn unit_of_name(name: &str) -> Unit {
    FIXED_NAMES
        .iter()
        .position(|n| *n == name)
        .map_or(Unit::Count, unit)
}

/// One line of a frame file for the record `v` of frame `n`: `base` is the tick the trace began at, `freq` the ticks
/// a second, `epoch_ms` the wall clock at `base`.
pub fn csv_line(n: u64, v: &[u64; NF], base: u64, freq: u64, epoch_ms: u64) -> String {
    use std::fmt::Write as _;
    let us = |t: u64| (u128::from(t) * 1_000_000 / u128::from(freq.max(1))) as u64;
    let stamp = |t: u64| {
        if t == 0 {
            0
        } else {
            us(t.saturating_sub(base))
        }
    };
    let wall = if v[T_RET] == 0 {
        0
    } else {
        epoch_ms + stamp(v[T_RET]) / 1000
    };
    let mut line = format!("{n},{wall}");
    for (i, &x) in v.iter().enumerate() {
        let shown = match unit(i) {
            Unit::Stamp => stamp(x),
            Unit::Span => us(x),
            Unit::Count => x,
        };
        let _ = write!(line, ",{shown}");
    }
    line
}

/// Kinds of event in the event file (`t_us,kind,frame,a,b,c`).
pub const EV_SEND: u64 = 1;
pub const EV_DONE: u64 = 2;
pub const EV_LANE_WAIT: u64 = 3;
pub const EV_TITLE_WAIT: u64 = 4;
pub const EV_TRANSLATED: u64 = 5;
pub const EV_PT_WAIT: u64 = 6;
pub const EV_FENCE_SET: u64 = 7;
pub const EV_FENCE_ASK: u64 = 8;
pub const EV_PT_WOKEN: u64 = 9;
pub const EV_TWAIT: u64 = 10;
pub const EV_TWAKE: u64 = 11;
pub const EV_OURS: u64 = 12;
pub const EV_THREAD: u64 = 13;
pub const EV_CALLERS: u64 = 15;
pub const EV_OWN: u64 = 16;

/// Threads the trace numbers (12 bits).
pub const THREADS_MOST: u32 = 4096;

/// The `a` of a title thread's wait or call of ours: its length in microseconds (24 bits, saturating), the thread's number
/// (12 bits) and the thread's processor cycles in units of 1024 (28 bits, wrapping: differences of < 60 s read right).
pub fn pack_cycles(us: u64, tidx: u32, cycles: u64) -> u64 {
    us.min(0xff_ffff) | ((u64::from(tidx) & 0xfff) << 24) | (((cycles >> 10) & 0x0fff_ffff) << 36)
}

/// Length in microseconds, thread number and cycles (units of 1024, 28 bits) out of [`pack_cycles`].
pub fn unpack_cycles(a: u64) -> (u64, u32, u64) {
    (a & 0xff_ffff, ((a >> 24) & 0xfff) as u32, a >> 36)
}

/// The words of a kind 16 event (TITLE6): the thread's number, the kind of event it follows, and seven cumulative counters in
/// microseconds (the first 40 bits, the rest 21 bits each, wrapping: differences of two read right while under 2 s apart).
pub fn pack_own(src: u64, tidx: u32, c: [u64; 7]) -> [u64; 3] {
    const M21: u64 = (1 << 21) - 1;
    let a = (u64::from(tidx) & 0xffff) | ((src & 0xff) << 16) | ((c[0] & ((1 << 40) - 1)) << 24);
    let b = (c[1] & M21) | ((c[2] & M21) << 21) | ((c[3] & M21) << 42);
    let cc = (c[4] & M21) | ((c[5] & M21) << 21) | ((c[6] & M21) << 42);
    [a, b, cc]
}

/// The kind of event it follows, the thread's number and the counters out of [`pack_own`].
pub fn unpack_own(a: u64, b: u64, c: u64) -> (u64, u32, [u64; 7]) {
    const M21: u64 = (1 << 21) - 1;
    (
        (a >> 16) & 0xff,
        (a & 0xffff) as u32,
        [a >> 24, b & M21, (b >> 21) & M21, (b >> 42) & M21, c & M21, (c >> 21) & M21, (c >> 42) & M21],
    )
}

/// The `b` of a wake: its kind (4 bits), what it gave (a semaphore's count, 8 bits, saturating), the thread's number (12
/// bits) and its cycles in units of 1024 (40 bits).
pub fn pack_wake(kind: u64, count: u64, tidx: u32, cycles: u64) -> u64 {
    (kind & 0xf)
        | count.min(255) << 4
        | (u64::from(tidx) & 0xfff) << 12
        | ((cycles >> 10) & 0xff_ffff_ffff) << 24
}

/// Kind, count, thread number and cycles (units of 1024) out of [`pack_wake`].
pub fn unpack_wake(b: u64) -> (u64, u64, u32, u64) {
    (
        b & 0xf,
        (b >> 4) & 0xff,
        ((b >> 12) & 0xfff) as u32,
        b >> 24,
    )
}

/// The `b` of a present thread's wait: what it waited on (the handle, the address, or the time of a sleep) shifted past
/// the two bits of the kind of wait (0 object, 1 address, 2 condition variable, 3 sleep).
pub fn pt_wait_what(class: usize, what: usize) -> u64 {
    ((what as u64) << 2) | (class.min(3) as u64)
}

/// The kind of wait and what it waited on, out of [`pt_wait_what`].
pub fn pt_wait_parts(b: u64) -> (usize, u64) {
    ((b & 3) as usize, b >> 2)
}

/// What an event line explains, for the head of the file.
pub const EVENT_KINDS: &str = "kinds: 1 send (a: the card clock's signal value) | 2 done (a: the value, b: when it was sent, us) | 3 lane wait (t: its end, a: its length us, b: the kind of wait, c: who is waited for; for kind 22, idle at a fence or a value not met: the path of the value in bits 0-3 (0 no signal yet, 1 the title's CPU signal, 2-4 a graphics, compute, copy queue's signal the lane has not reached, 5-7 the same sent behind flights in the air, 8 held behind the queue's own wait, 9 joined to a submission, 10 a memory value, 11 other behind flights, 12 other queue, 13 the first entry is not a wait, 14 joined behind flights, 15 held behind flights), the waiting thread in bits 4-7 (0 the one lane, 1 main, 2 compute), the signal's age in us from bit 8: `waittags`) | 4 title wait (t: its end, a: its length us, b: 0 present, 1 room, 2 drain, 3 pace) | 5 recording translated (a: when it was made, us) | 6 the present thread waited in an import (t: its end, a: its length us, b: what it waited on shifted left 2 | 0 object 1 address 2 condition variable 3 sleep, c: the title code that called) | 7 a fence of ours set an event the title asked for (a: the event, b: the fence, c: the value) | 8 the title asked a fence to set an event, not reached yet (a: the event, b: the fence, c: the value) | 9 the title set the event the present thread waits on (a: the event, b: the title code that called, c: the thread) | 10 a title thread waited 300 us or more in an import (t: its end, a: us in bits 0-23, thread number in 24-35, its cycles/1024 in 36-63; b and c as kind 6) | 11 a title thread woke what a thread waits on (a: the handle or address, b: kind 0 SetEvent 1 ReleaseSemaphore 2 PulseEvent 3 WakeByAddressSingle 4 WakeByAddressAll 5 WakeConditionVariable 6 WakeAllConditionVariable 7 Nt call in bits 0-3, count 4-11, thread 12-23, its cycles/1024 from bit 24; c: the title code that called) | 12 a title thread was in one of our calls 300 us or more (t: its end, a: as kind 10, b: 0 map pages 1 unmap 2 scatter 3 alias map 4 virtual alloc 5 virtual free, c: pages) | 13 a thread was numbered (a: its number, b: its thread id, c: where it began) | 15 the callers above the one of the event just before it of the same thread (a: thread number | that event's kind << 16, b, c: the two return addresses above it) | 16 a title thread's counters of time in our code, said with each kind 10 and kind 11 event of the same moment (VICTORY_TITLE_OWN; a: thread number in bits 0-15, the kind 10 or 11 it follows in bits 16-23, its waits in imports of any length in microseconds from bit 24 (cumulative, 40 bits); b: the write-fault handler without its waits, the wait for the guards in it, our memory calls, as cumulative microseconds in 21 bits each from bits 0, 21 and 42 (wrapping: read differences of two); c: the counted locks waited for, our other families of calls (descriptors, queue, page-mapping copies, fences, files, audio), the time inside Sleep(0) and SwitchToThread, as b)";

/// One line of the event file for an event of `kind` of frame `frame` that happened at `t` (ticks); `a`, `b`, `c` are as
/// the kind says (ticks where a duration or a moment is meant).
pub fn event_line(kind: u64, t: u64, frame: u64, abc: [u64; 3], clock: (u64, u64)) -> String {
    let [a, b, c] = abc;
    let (base, freq) = clock;
    let us = |t: u64| (u128::from(t) * 1_000_000 / u128::from(freq.max(1))) as u64;
    let stamp = |t: u64| {
        if t == 0 {
            0
        } else {
            us(t.saturating_sub(base))
        }
    };
    let (a, b) = match kind {
        EV_DONE => (a, stamp(b)),
        EV_LANE_WAIT | EV_TITLE_WAIT | EV_PT_WAIT => (us(a), b),
        EV_TRANSLATED => (stamp(a), b),
        _ => (a, b),
    };
    format!("{},{kind},{frame},{a},{b},{c}", stamp(t))
}

/// A frame as the analysis sees it, in milliseconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub n: u64,
    /// The title's Present N returned this long after Present N-1 did.
    pub period: f64,
    /// The title stood at Present N waiting for the lane.
    pub gate: f64,
    /// The title's own frame: Present N-1's return to Present N's call.
    pub title_span: f64,
    /// Of it, the title was blocked in our code: for room in the line, in drains, and in the frame-event sleeps.
    pub room: f64,
    pub drain: f64,
    pub pace: f64,
    /// The present thread's blocking waits in the title's imports, and its processor time (0: not known).
    pub pt_wait: f64,
    pub pt_cpu: f64,
    /// The lane's Present N ended this long after its Present N-1 did.
    pub lane_cycle: f64,
    /// The lane's waits in lane frame N by group.
    pub lane: [f64; GROUPS],
    /// The card's time with the frame's sends, and standing with nothing queued before them.
    pub card_busy: f64,
    pub card_gap: f64,
    /// The longest time from a recording's making to its translation's end.
    pub tr_latency: f64,
    /// The lane's phases in lane frame N: their own time, and the part of it the lane stood waiting.
    pub phase: PerPhase,
    pub phase_wait: PerPhase,
}

/// A number for each of the lane's phases (ms): an array longer than the 32 that `Default` is made for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerPhase(pub [f64; PHASES]);

impl Default for PerPhase {
    fn default() -> PerPhase {
        PerPhase([0.0; PHASES])
    }
}

impl std::ops::Index<usize> for PerPhase {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 {
        &self.0[i]
    }
}

impl std::ops::IndexMut<usize> for PerPhase {
    fn index_mut(&mut self, i: usize) -> &mut f64 {
        &mut self.0[i]
    }
}

/// The title's wait at the present that makes a frame lane-bound, at least (ms).
pub const GATE_LEAST: f64 = 1.0;

/// Which side set the frame's period.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    /// The title stood at the present: the lane's Present N-1 ended after the title called Present N.
    Lane,
    /// It did not: the title's own frame was the longer.
    Title,
}

pub fn bound(r: &Row) -> Bound {
    if r.gate >= GATE_LEAST.max(0.05 * r.period) {
        Bound::Lane
    } else {
        Bound::Title
    }
}

/// A row from the record `cur` of frame N and the record `prev` of frame N-1 (all zero for the first frame), `freq` ticks a
/// second, `cycles_per_us` the processor cycles in a microsecond (0: not known). `None` when the frame has no present
/// return yet or the one before it has none.
pub fn row(
    n: u64,
    prev: &[u64; NF],
    cur: &[u64; NF],
    freq: u64,
    cycles_per_us: f64,
) -> Option<Row> {
    if cur[T_RET] == 0 || prev[T_RET] == 0 || cur[T_RET] < prev[T_RET] {
        return None;
    }
    let ms = |t: u64| t as f64 * 1000.0 / freq.max(1) as f64;
    let between = |a: u64, b: u64| {
        if a == 0 || b == 0 || b < a {
            0.0
        } else {
            ms(b - a)
        }
    };
    let mut lane = [0.0; GROUPS];
    for (g, slot) in lane.iter_mut().enumerate() {
        *slot = ms(cur[LW_GROUP + g]);
    }
    let (mut phase, mut phase_wait) = (PerPhase::default(), PerPhase::default());
    for i in 0..PHASES {
        phase[i] = ms(cur[LP_SELF + i]);
        phase_wait[i] = ms(cur[LP_WAIT + i]);
    }
    let cpu = if cycles_per_us > 0.0 && cur[PT_CYC] > prev[PT_CYC] && prev[PT_CYC] != 0 {
        (cur[PT_CYC] - prev[PT_CYC]) as f64 / cycles_per_us / 1000.0
    } else {
        0.0
    };
    Some(Row {
        n,
        period: between(prev[T_RET], cur[T_RET]),
        gate: ms(cur[W_PRESENT]),
        title_span: between(prev[T_RET], cur[T_CALL]),
        room: ms(cur[W_ROOM]),
        drain: ms(cur[W_DRAIN]),
        pace: ms(cur[W_PACE]),
        pt_wait: ms(cur[PT_WAIT_OBJ] + cur[PT_WAIT_ADDR] + cur[PT_WAIT_COND] + cur[PT_WAIT_SLEEP]),
        pt_cpu: cpu,
        lane_cycle: between(prev[L_PRES_END], cur[L_PRES_END]),
        lane,
        card_busy: ms(cur[G_BUSY]),
        card_gap: ms(cur[G_GAP]),
        tr_latency: ms(cur[TR_LAT_MAX]),
        phase,
        phase_wait,
    })
}

/// Names of the parts a lane-bound frame's period is split in, in order: the lane's own work, then the lane's waits by
/// group (whoever the lane waits for is the one the frame waits for at that moment).
pub const LANE_PARTS: [&str; GROUPS + 1] = [
    "lane_cpu",
    "card",
    "landing",
    "heaps",
    "kept",
    "stage_a",
    "title_locks",
    "display",
    "other",
    "idle_title",
    "idle_translate",
    "idle_gate",
];

/// A lane-bound frame's period split by who the frame waits for: index 0 is the lane's own work (its cycle less every
/// wait it counted: processor time, and time not on a core), then the groups in [`GROUP_NAMES`] order.
pub fn lane_split(r: &Row) -> [f64; GROUPS + 1] {
    let waits: f64 = r.lane.iter().sum();
    let mut out = [0.0; GROUPS + 1];
    out[0] = (r.lane_cycle - waits).max(0.0);
    out[1..].copy_from_slice(&r.lane);
    out
}

/// Names of the parts of a title-bound frame: the title's own time, the time it was blocked on the lane (room, drain)
/// and the pacing sleeps.
pub const TITLE_PARTS: [&str; 4] = ["title_own", "room", "drain", "pace"];

pub fn title_split(r: &Row) -> [f64; 4] {
    let blocked = r.room + r.drain + r.pace;
    [(r.title_span - blocked).max(0.0), r.room, r.drain, r.pace]
}

/// The slack of each stage in a frame: how much longer it could have taken without moving the period (ms).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Slack {
    /// The title: its wait at the present.
    pub title: f64,
    /// The lane: the time it stood idle (nothing in the line, lists not translated, a fence or value not met).
    pub lane: f64,
    /// The card: the period less the time it was busy with the frame's sends.
    pub card: f64,
}

pub fn slack(r: &Row) -> Slack {
    Slack {
        title: r.gate,
        lane: r.lane[G_IDLE_TITLE] + r.lane[G_IDLE_TRANSLATE] + r.lane[G_IDLE_GATE],
        card: (r.period - r.card_busy).max(0.0),
    }
}

/// A sorted copy's value at `q` (0..1), by the nearest rank.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let at = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[at.min(sorted.len() - 1)]
}

/// What a window of frames comes to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub frames: usize,
    pub p50: f64,
    pub p95: f64,
    pub lane_bound: usize,
    pub title_bound: usize,
    /// Mean split of the lane-bound frames' periods, and their mean period.
    pub lane_period: f64,
    pub lane_parts: [f64; GROUPS + 1],
    /// The same for the title-bound frames.
    pub title_period: f64,
    pub title_parts: [f64; 4],
    /// Mean slack over all frames.
    pub slack: Slack,
    /// Mean time the card was busy / standing empty, and the longest translation latency's mean.
    pub card_busy: f64,
    pub card_gap: f64,
    pub tr_latency: f64,
    /// Mean of the present thread's waits and processor time (frames that know it).
    pub pt_wait: f64,
    pub pt_cpu: f64,
    /// Mean of the lane's phases over all frames (ms a frame): their own time, and the part of it spent waiting.
    pub phase: PerPhase,
    pub phase_wait: PerPhase,
}

pub fn summarize(rows: &[Row]) -> Summary {
    let mut s = Summary {
        frames: rows.len(),
        ..Summary::default()
    };
    if rows.is_empty() {
        return s;
    }
    let mut periods: Vec<f64> = rows.iter().map(|r| r.period).collect();
    periods.sort_by(|a, b| a.total_cmp(b));
    s.p50 = percentile(&periods, 0.5);
    s.p95 = percentile(&periods, 0.95);
    let n = rows.len() as f64;
    let (mut lane_n, mut title_n) = (0usize, 0usize);
    for r in rows {
        match bound(r) {
            Bound::Lane => {
                lane_n += 1;
                s.lane_period += r.period;
                for (acc, x) in s.lane_parts.iter_mut().zip(lane_split(r)) {
                    *acc += x;
                }
            }
            Bound::Title => {
                title_n += 1;
                s.title_period += r.period;
                for (acc, x) in s.title_parts.iter_mut().zip(title_split(r)) {
                    *acc += x;
                }
            }
        }
        let k = slack(r);
        s.slack.title += k.title / n;
        s.slack.lane += k.lane / n;
        s.slack.card += k.card / n;
        s.card_busy += r.card_busy / n;
        s.card_gap += r.card_gap / n;
        s.tr_latency += r.tr_latency / n;
        s.pt_wait += r.pt_wait / n;
        s.pt_cpu += r.pt_cpu / n;
        for i in 0..PHASES {
            s.phase[i] += r.phase[i] / n;
            s.phase_wait[i] += r.phase_wait[i] / n;
        }
    }
    s.lane_bound = lane_n;
    s.title_bound = title_n;
    if lane_n > 0 {
        let d = lane_n as f64;
        s.lane_period /= d;
        s.lane_parts.iter_mut().for_each(|x| *x /= d);
    }
    if title_n > 0 {
        let d = title_n as f64;
        s.title_period /= d;
        s.title_parts.iter_mut().for_each(|x| *x /= d);
    }
    s
}

impl Summary {
    /// The line of the lane's phases (nothing for a window with no frame, or none stamped): each phase's own time a frame
    /// (waits included, the part that was a wait in brackets), largest first.
    pub fn phases_line(&self) -> Option<String> {
        use std::fmt::Write as _;
        let total: f64 = self.phase.0.iter().sum();
        if self.frames == 0 || total <= 0.0 {
            return None;
        }
        let mut order: Vec<usize> = (0..PHASES).collect();
        order.sort_by(|&a, &b| self.phase[b].total_cmp(&self.phase[a]));
        let mut text = format!(
            "lane phases, last window (VICTORY_CRIT): {} frames, {total:.1} ms a frame in phases, the lane's own time in each (of it waiting):",
            self.frames
        );
        for i in order {
            if self.phase[i] >= 0.05 {
                let _ = write!(text, " {} {:.1}", PHASE_NAMES[i], self.phase[i]);
                if self.phase_wait[i] >= 0.05 {
                    let _ = write!(text, " ({:.1})", self.phase_wait[i]);
                }
            }
        }
        Some(text)
    }

    /// The line the log gets (nothing for a window with no frame).
    pub fn line(&self) -> Option<String> {
        use std::fmt::Write as _;
        if self.frames == 0 {
            return None;
        }
        let pct = |k: usize| 100.0 * k as f64 / self.frames as f64;
        let mut text = format!(
            "critical path, last window (VICTORY_CRIT): {} frames, period p50 {:.1} ms p95 {:.1}; bound by the lane {:.0} % \
             (the title waited at the present), by the title {:.0} %",
            self.frames,
            self.p50,
            self.p95,
            pct(self.lane_bound),
            pct(self.title_bound)
        );
        if self.lane_bound > 0 {
            let _ = write!(text, "; lane-bound frame {:.1} ms =", self.lane_period);
            for (name, ms) in LANE_PARTS.iter().zip(self.lane_parts) {
                if ms >= 0.05 {
                    let _ = write!(text, " {name} {ms:.1}");
                }
            }
        }
        if self.title_bound > 0 {
            let _ = write!(text, "; title-bound frame {:.1} ms =", self.title_period);
            for (name, ms) in TITLE_PARTS.iter().zip(self.title_parts) {
                if ms >= 0.05 {
                    let _ = write!(text, " {name} {ms:.1}");
                }
            }
        }
        let _ = write!(
            text,
            "; slack (ms a frame) title {:.1} lane {:.1} card {:.1}; card busy {:.1} standing empty before sends {:.1}; \
             longest translation latency {:.1}",
            self.slack.title,
            self.slack.lane,
            self.slack.card,
            self.card_busy,
            self.card_gap,
            self.tr_latency
        );
        if self.pt_wait > 0.0 || self.pt_cpu > 0.0 {
            let _ = write!(
                text,
                "; the title's present thread: waits in its imports {:.1} ms, processor {:.1} ms",
                self.pt_wait, self.pt_cpu
            );
        }
        Some(text)
    }
}

/// What the card did for a send that was made at `sent` and found complete at `done`, after the one before it was
/// complete at `prev_done` (0: none): the time it was busy with it (a queue runs its submissions in order, so it began
/// when the send was made or when the one before it ended, whichever was later), and the time it stood with nothing queued
/// before it (the gap between the end of the one before and the send).
pub fn busy_gap(prev_done: u64, sent: u64, done: u64) -> (u64, u64) {
    let began = sent.max(prev_done);
    let busy = done.saturating_sub(began);
    let gap = if prev_done == 0 {
        0
    } else {
        sent.saturating_sub(prev_done)
    };
    (busy, gap)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREQ: u64 = 10_000_000;

    fn ticks(ms: f64) -> u64 {
        (ms * FREQ as f64 / 1000.0) as u64
    }

    /// A record of a frame: present returns at `ret` ms, calls at `call`, the lane's Present ends at `lane_end`.
    fn rec(ret: f64, call: f64, lane_end: f64, wait: f64) -> [u64; NF] {
        let mut v = [0u64; NF];
        v[T_RET] = ticks(ret);
        v[T_CALL] = ticks(call);
        v[L_PRES_END] = ticks(lane_end);
        v[W_PRESENT] = ticks(wait);
        v
    }

    #[test]
    fn the_names_the_units_and_the_header_agree() {
        assert_eq!(FIXED_NAMES.len(), LW_GROUP);
        assert_eq!(NF, LW_GROUP + GROUPS + WAIT_KINDS + 2 * PHASES);
        assert_eq!(PHASE_NAMES.len(), PHASES);
        let cols = header().split(',').count();
        assert_eq!(cols, 2 + NF);
        // Stamps and spans are in microseconds, counts are not.
        let h = header();
        assert!(
            h.contains(",t_ret_us,") && h.contains(",w_present_us,") && h.contains(",submits,")
        );
        assert!(h.contains(",lw_card_us,"));
        assert!(h.contains(",lk_flights_us,"));
        assert!(h.contains(",lp_step_us,") && h.contains(",lp_present_meter_us,"));
        assert!(h.contains(",lpw_flights_us,") && h.ends_with(",lpw_plan_steps_us"));
        assert_eq!(unit(T_RET), Unit::Stamp);
        assert_eq!(unit(W_ROOM), Unit::Span);
        assert_eq!(unit(SUBMITS), Unit::Count);
        assert_eq!(unit(PT_CYC), Unit::Count);
        assert_eq!(unit(LW_KIND + 3), Unit::Span);
    }

    #[test]
    fn the_phases_have_one_column_each_in_the_order_of_their_ids() {
        // (Each id is the place of its name: the hooks name a phase by the constant, the file by the name.)
        let ids = [
            (p::STEP, "step"),
            (p::JOB, "job"),
            (p::EXEC, "exec"),
            (p::LOCK, "lock"),
            (p::PLAN, "plan"),
            (p::FLIGHTS, "flights"),
            (p::SWEEP, "sweep"),
            (p::GATHER, "gather"),
            (p::ASK, "ask"),
            (p::STALE, "stale"),
            (p::AHEAD, "ahead"),
            (p::STEPS, "steps"),
            (p::FLUSH, "flush"),
            (p::SNAP, "snap"),
            (p::EARLY, "early"),
            (p::CARD, "card"),
            (p::HEAPS, "heaps"),
            (p::SEND, "send"),
            (p::NOTE, "note"),
            (p::SETTLE, "settle"),
            (p::LAND, "land"),
            (p::PRESENT_PREP, "present_prep"),
            (p::PRESENT_SEND, "present_send"),
            (p::PRESENT_SL, "present_sl"),
            (p::PRESENT_SC, "present_sc"),
            (p::PRESENT_AFTER, "present_after"),
            (p::PRESENT_METER, "present_meter"),
            (p::SWEEP_MEMORY, "sweep_memory"),
            (p::SWEEP_POOL, "sweep_pool"),
            (p::SWEEP_LIBRARY, "sweep_library"),
            (p::SWEEP_SHADOW, "sweep_shadow"),
            (p::SWEEP_TEXTURE, "sweep_texture"),
            (p::SWEEP_RESOURCE, "sweep_resource"),
            (p::CRIT_LINE, "crit_line"),
            (p::KEPT_FRONT, "kept_front"),
            (p::KEPT_AHEAD, "kept_ahead"),
            (p::KEPT_FLUSH_COPY, "kept_flush_copy"),
            (p::KEPT_FLUSH_RUN, "kept_flush_run"),
            (p::KEPT_FLUSH_END, "kept_flush_end"),
            (p::KEPT_SEND, "kept_send"),
            (p::KEPT_CARD, "kept_card"),
            (p::KEPT_STALE, "kept_stale"),
            (p::KEPT_SNAP, "kept_snap"),
            (p::CARD_DECLARE, "card_declare"),
            (p::CARD_PENDING, "card_pending"),
            (p::CARD_BEFORE, "card_before"),
            (p::PLAN_STEPS, "plan_steps"),
        ];
        assert_eq!(ids.len(), PHASES);
        for (id, name) in ids {
            assert_eq!(PHASE_NAMES[id], name);
        }
        let header = header();
        let cols: Vec<&str> = header.split(',').collect();
        assert_eq!(cols[2 + LP_SELF + p::HEAPS], "lp_heaps_us");
        assert_eq!(cols[2 + LP_WAIT + p::HEAPS], "lpw_heaps_us");
        assert_eq!(unit(LP_SELF + p::SEND), Unit::Span);
        assert_eq!(unit(LP_WAIT + p::SEND), Unit::Span);
        let mut v = [0u64; NF];
        v[LP_SELF + p::SWEEP] = ticks(12.5);
        v[LP_WAIT + p::SWEEP] = ticks(3.0);
        let line = csv_line(1, &v, 0, FREQ, 0);
        let cells: Vec<&str> = line.split(',').collect();
        assert_eq!(cells[2 + LP_SELF + p::SWEEP], "12500");
        assert_eq!(cells[2 + LP_WAIT + p::SWEEP], "3000");
    }

    #[test]
    fn the_lane_phases_of_a_window_are_a_line_largest_first_with_what_was_waited() {
        let mut a = lane_row(100.0, 20.0, 20.0, 60.0);
        a.phase[p::STEPS] = 30.0;
        a.phase[p::FLIGHTS] = 10.0;
        a.phase_wait[p::FLIGHTS] = 8.0;
        a.phase[p::SEND] = 0.01;
        let mut b = lane_row(100.0, 20.0, 20.0, 60.0);
        b.phase[p::STEPS] = 50.0;
        b.phase[p::FLIGHTS] = 14.0;
        b.phase_wait[p::FLIGHTS] = 10.0;
        let s = summarize(&[a, b]);
        assert!((s.phase[p::STEPS] - 40.0).abs() < 1e-9);
        let line = s.phases_line().unwrap();
        assert!(
            line.contains("2 frames, 52.0 ms a frame in phases"),
            "{line}"
        );
        let (steps, flights) = (line.find("steps 40.0"), line.find("flights 12.0 (9.0)"));
        assert!(
            steps.is_some() && flights.is_some() && steps < flights,
            "{line}"
        );
        // (Under 0.05 ms is not said.)
        assert!(!line.contains("send"));
        // No phase stamped: no line.
        assert!(
            summarize(&[lane_row(100.0, 20.0, 20.0, 60.0)])
                .phases_line()
                .is_none()
        );
        assert!(summarize(&[]).phases_line().is_none());
    }

    #[test]
    fn a_row_reads_the_phases_of_its_record() {
        let prev = rec(100.0, 90.0, 99.0, 5.0);
        let mut cur = rec(200.0, 190.0, 199.0, 5.0);
        cur[LP_SELF + p::ASK] = ticks(4.0);
        cur[LP_WAIT + p::ASK] = ticks(1.5);
        let r = row(2, &prev, &cur, FREQ, 0.0).unwrap();
        assert!((r.phase[p::ASK] - 4.0).abs() < 1e-6);
        assert!((r.phase_wait[p::ASK] - 1.5).abs() < 1e-6);
        assert_eq!(r.phase[p::STEP], 0.0);
    }

    #[test]
    fn a_csv_line_has_a_column_for_each_field_in_microseconds() {
        let mut v = [0u64; NF];
        v[T_RET] = ticks(250.0) + 7;
        v[W_PRESENT] = ticks(21.5);
        v[SUBMITS] = 9;
        let line = csv_line(42, &v, 7, FREQ, 1_000_000);
        let cells: Vec<&str> = line.split(',').collect();
        assert_eq!(cells.len(), 2 + NF);
        assert_eq!(cells[0], "42");
        assert_eq!(cells[1], "1000250");
        assert_eq!(cells[2 + T_RET], "250000");
        assert_eq!(cells[2 + W_PRESENT], "21500");
        assert_eq!(cells[2 + SUBMITS], "9");
        // A stamp that was never set stays 0 whatever the base is.
        assert_eq!(cells[2 + L_PRES_END], "0");
    }

    #[test]
    fn the_groups_follow_who_is_waited_for_and_the_idle_kinds_stand_apart() {
        assert_eq!(group(12, 0), G_CARD);
        assert_eq!(group(12, 1), G_LANDING);
        assert_eq!(group(9, 3), G_HEAPS);
        assert_eq!(group(4, 4), G_KEPT);
        assert_eq!(group(17, 5), G_STAGE_A);
        assert_eq!(group(2, 2), G_TITLE_LOCKS);
        assert_eq!(group(19, 7), G_DISPLAY);
        assert_eq!(group(0, 8), G_OTHER);
        assert_eq!(group(20, 2), G_IDLE_TITLE);
        assert_eq!(group(21, 6), G_IDLE_TRANSLATE);
        assert_eq!(group(22, 0), G_IDLE_GATE);
        for kind in 0..WAIT_KINDS {
            for who in 0..9 {
                assert!(group(kind, who) < GROUPS);
            }
        }
    }

    #[test]
    fn a_row_needs_two_returns_and_measures_the_period_between_them() {
        let prev = rec(100.0, 90.0, 99.0, 0.0);
        let cur = rec(205.0, 150.0, 204.0, 40.0);
        let r = row(7, &prev, &cur, FREQ, 0.0).unwrap();
        assert_eq!(r.n, 7);
        assert!((r.period - 105.0).abs() < 1e-6);
        assert!((r.gate - 40.0).abs() < 1e-6);
        assert!((r.title_span - 50.0).abs() < 1e-6);
        assert!((r.lane_cycle - 105.0).abs() < 1e-6);
        let none = [0u64; NF];
        assert!(row(1, &none, &cur, FREQ, 0.0).is_none());
        assert!(row(1, &prev, &none, FREQ, 0.0).is_none());
        assert!(row(1, &cur, &prev, FREQ, 0.0).is_none());
    }

    #[test]
    fn the_processor_time_of_the_present_thread_needs_both_cycle_counts() {
        let mut prev = rec(100.0, 90.0, 99.0, 0.0);
        let mut cur = rec(200.0, 190.0, 199.0, 0.0);
        prev[PT_CYC] = 1_000_000;
        cur[PT_CYC] = 1_000_000 + 3_600_000 * 50;
        // 3.6 cycles per ns = 3600 a microsecond: 50 ms of processor time.
        let r = row(2, &prev, &cur, FREQ, 3600.0).unwrap();
        assert!((r.pt_cpu - 50.0).abs() < 1e-6, "{}", r.pt_cpu);
        assert_eq!(row(2, &prev, &cur, FREQ, 0.0).unwrap().pt_cpu, 0.0);
        prev[PT_CYC] = 0;
        assert_eq!(row(2, &prev, &cur, FREQ, 3600.0).unwrap().pt_cpu, 0.0);
    }

    #[test]
    fn a_frame_is_lane_bound_when_the_title_stood_at_the_present() {
        let mut r = Row {
            period: 100.0,
            gate: 30.0,
            ..Row::default()
        };
        assert_eq!(bound(&r), Bound::Lane);
        r.gate = 0.5;
        assert_eq!(bound(&r), Bound::Title);
        // A wait under 5 % of a long frame is not a gate.
        r = Row {
            period: 400.0,
            gate: 15.0,
            ..Row::default()
        };
        assert_eq!(bound(&r), Bound::Title);
        r.gate = 25.0;
        assert_eq!(bound(&r), Bound::Lane);
        r = Row {
            period: 400.0,
            gate: 19.0,
            ..Row::default()
        };
        assert_eq!(bound(&r), Bound::Title);
    }

    #[test]
    fn a_lane_bound_period_is_split_by_who_the_lane_waits_for_and_adds_up() {
        let mut r = Row {
            period: 110.0,
            gate: 25.0,
            lane_cycle: 110.0,
            ..Row::default()
        };
        r.lane[G_CARD] = 25.0;
        r.lane[G_LANDING] = 4.0;
        r.lane[G_HEAPS] = 6.0;
        r.lane[G_IDLE_TITLE] = 1.0;
        let split = lane_split(&r);
        assert!((split[0] - 74.0).abs() < 1e-9);
        assert_eq!(split[1 + G_CARD], 25.0);
        let sum: f64 = split.iter().sum();
        assert!((sum - 110.0).abs() < 1e-9);
        // Waits longer than the cycle (clock noise) leave the lane's own work at 0, not negative.
        r.lane_cycle = 30.0;
        assert_eq!(lane_split(&r)[0], 0.0);
    }

    #[test]
    fn a_title_bound_period_is_split_into_its_own_time_and_what_it_was_blocked_on() {
        let r = Row {
            period: 90.0,
            title_span: 90.0,
            room: 6.0,
            drain: 4.0,
            pace: 0.0,
            ..Row::default()
        };
        let split = title_split(&r);
        assert!((split[0] - 80.0).abs() < 1e-9);
        assert_eq!(split[1], 6.0);
        assert!((split.iter().sum::<f64>() - 90.0).abs() < 1e-9);
    }

    #[test]
    fn slack_is_what_each_stage_could_lose_without_moving_the_period() {
        let mut r = Row {
            period: 100.0,
            gate: 22.0,
            card_busy: 70.0,
            ..Row::default()
        };
        r.lane[G_IDLE_TITLE] = 1.0;
        r.lane[G_IDLE_TRANSLATE] = 0.5;
        r.lane[G_IDLE_GATE] = 0.25;
        r.lane[G_CARD] = 30.0;
        let k = slack(&r);
        assert_eq!(k.title, 22.0);
        assert!((k.lane - 1.75).abs() < 1e-9);
        assert!((k.card - 30.0).abs() < 1e-9);
    }

    fn lane_row(period: f64, gate: f64, card_wait: f64, busy: f64) -> Row {
        let mut r = Row {
            period,
            gate,
            lane_cycle: period,
            card_busy: busy,
            ..Row::default()
        };
        r.lane[G_CARD] = card_wait;
        r
    }

    #[test]
    fn a_summary_counts_the_bounds_and_averages_each_kind_of_frame_apart() {
        let mut rows = vec![
            lane_row(100.0, 20.0, 20.0, 60.0),
            lane_row(120.0, 30.0, 40.0, 90.0),
        ];
        rows.push(Row {
            period: 80.0,
            gate: 0.0,
            title_span: 80.0,
            room: 8.0,
            ..Row::default()
        });
        rows.push(Row {
            period: 80.0,
            gate: 0.0,
            title_span: 80.0,
            room: 0.0,
            ..Row::default()
        });
        let s = summarize(&rows);
        assert_eq!((s.frames, s.lane_bound, s.title_bound), (4, 2, 2));
        assert!((s.lane_period - 110.0).abs() < 1e-9);
        assert!((s.lane_parts[1 + G_CARD] - 30.0).abs() < 1e-9);
        assert!((s.lane_parts[0] - 80.0).abs() < 1e-9);
        assert!((s.title_period - 80.0).abs() < 1e-9);
        assert!((s.title_parts[0] - 76.0).abs() < 1e-9);
        assert!((s.title_parts[1] - 4.0).abs() < 1e-9);
        assert!((s.slack.title - 12.5).abs() < 1e-9);
        assert!(
            (s.p50 - 100.0).abs() < 1e-9
                || (s.p50 - 80.0).abs() < 1e-9
                || (s.p50 - 120.0).abs() < 1e-9
        );
        assert!((s.p95 - 120.0).abs() < 1e-9);
        assert!((s.card_busy - 37.5).abs() < 1e-9);
        let line = s.line().unwrap();
        assert!(
            line.contains("4 frames") && line.contains("bound by the lane 50 %"),
            "{line}"
        );
        assert!(
            line.contains("lane-bound frame 110.0 ms = lane_cpu 80.0 card 30.0"),
            "{line}"
        );
        assert!(
            line.contains("title-bound frame 80.0 ms = title_own 76.0 room 4.0"),
            "{line}"
        );
    }

    #[test]
    fn an_empty_window_says_nothing_and_a_window_of_one_frame_works() {
        assert!(summarize(&[]).line().is_none());
        let s = summarize(&[lane_row(100.0, 20.0, 20.0, 60.0)]);
        assert_eq!((s.p50, s.p95), (100.0, 100.0));
        assert!(s.line().unwrap().contains("1 frames"));
    }

    #[test]
    fn percentiles_take_the_nearest_rank() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&v, 0.5), 51.0);
        assert_eq!(percentile(&v, 0.95), 95.0);
        assert_eq!(percentile(&v, 1.0), 100.0);
        assert_eq!(percentile(&[], 0.5), 0.0);
        assert_eq!(percentile(&[3.0], 0.99), 3.0);
    }

    #[test]
    fn an_event_line_puts_moments_and_lengths_in_microseconds_since_the_base() {
        let base = 1000;
        let line = event_line(
            EV_LANE_WAIT,
            base + ticks(12.0),
            5,
            [ticks(3.0), 12, 0],
            (base, FREQ),
        );
        assert_eq!(line, "12000,3,5,3000,12,0");
        // An idle wait at a fence or a value says the path of the value in `c` (`waittags::pack`): the last field is read back.
        let c = crate::waittags::pack(crate::waittags::path::LATE_COMPUTE, 2, 1500);
        let line = event_line(EV_LANE_WAIT, base + ticks(12.0), 5, [ticks(0.74), 22, c], (base, FREQ));
        assert_eq!(line, format!("12000,3,5,740,22,{c}"));
        assert_eq!(crate::waittags::unpack(c), (crate::waittags::path::LATE_COMPUTE, 2, 1500));
        let line = event_line(
            EV_DONE,
            base + ticks(20.0),
            5,
            [77, base + ticks(8.0), 0],
            (base, FREQ),
        );
        assert_eq!(line, "20000,2,5,77,8000,0");
        let line = event_line(EV_SEND, base + ticks(1.0), 6, [78, 0, 0], (base, FREQ));
        assert_eq!(line, "1000,1,6,78,0,0");
        let line = event_line(
            EV_TRANSLATED,
            base + ticks(9.0),
            6,
            [base + ticks(2.0), 0, 0],
            (base, FREQ),
        );
        assert_eq!(line, "9000,5,6,2000,0,0");
        let line = event_line(
            EV_TITLE_WAIT,
            base + ticks(30.0),
            6,
            [ticks(25.0), 0, 0],
            (base, FREQ),
        );
        assert_eq!(line, "30000,4,6,25000,0,0");
        // The present thread's wait: its length in microseconds, what it waited on and the caller as they were given.
        let b = pt_wait_what(0, 0x5a4);
        let line = event_line(
            EV_PT_WAIT,
            base + ticks(40.0),
            7,
            [ticks(12.0), b, 0x7ff6_1234_5678],
            (base, FREQ),
        );
        assert_eq!(line, format!("40000,6,7,12000,{b},{}", 0x7ff6_1234_5678u64));
        // Fence events and the title's SetEvent are moments, their fields as given.
        let line = event_line(
            EV_FENCE_SET,
            base + ticks(41.0),
            7,
            [0x5a4, 0xabc0, 77],
            (base, FREQ),
        );
        assert_eq!(line, "41000,7,7,1444,43968,77");
        let line = event_line(
            EV_FENCE_ASK,
            base + ticks(2.0),
            7,
            [0x5a4, 0xabc0, 77],
            (base, FREQ),
        );
        assert_eq!(line, "2000,8,7,1444,43968,77");
        let line = event_line(
            EV_PT_WOKEN,
            base + ticks(3.0),
            7,
            [0x5a4, 0x7ff6_0000_0001, 9],
            (base, FREQ),
        );
        assert_eq!(line, format!("3000,9,7,1444,{},9", 0x7ff6_0000_0001u64));
    }

    #[test]
    fn what_a_present_thread_waited_on_and_how_survive_the_packing() {
        for class in 0..4 {
            for what in [0usize, 4, 0x5a4, 0x7ff6_0000_1000, 1_000] {
                assert_eq!(
                    pt_wait_parts(pt_wait_what(class, what)),
                    (class, what as u64)
                );
            }
        }
        // A kind of wait beyond the four is a sleep (the field has two bits).
        assert_eq!(pt_wait_parts(pt_wait_what(9, 8)), (3, 8));
    }

    #[test]
    fn a_title_threads_wait_and_wake_survive_the_packing() {
        let cyc = 123_456_789_000u64;
        let a = pack_cycles(25_000, 17, cyc);
        let (us, t, c) = unpack_cycles(a);
        assert_eq!((us, t), (25_000, 17));
        assert_eq!(c, (cyc >> 10) & 0x0fff_ffff);
        // The length saturates, the thread number keeps 12 bits, the cycles wrap (28 bits of units of 1024).
        assert_eq!(unpack_cycles(pack_cycles(u64::MAX, 4095, 0)).0, 0xff_ffff);
        assert_eq!(unpack_cycles(pack_cycles(1, 4095, 0)).1, 4095);
        let wrap = (1u64 << 38) + (5 << 10);
        assert_eq!(unpack_cycles(pack_cycles(1, 1, wrap)).2, 5);
        let b = pack_wake(1, 3, 99, cyc);
        let (kind, count, t, c) = unpack_wake(b);
        assert_eq!((kind, count, t), (1, 3, 99));
        assert_eq!(c, cyc >> 10);
        assert_eq!(unpack_wake(pack_wake(0, 9_999, 1, 0)).1, 255);
        // A kind and a count do not leak into the thread number.
        assert_eq!(unpack_wake(pack_wake(15, 255, 0, 0)).2, 0);
    }

    #[test]
    fn the_head_of_the_event_file_names_every_kind() {
        for kind in (1..=13).chain([15, 16]) {
            assert!(EVENT_KINDS.contains(&format!("{kind} ")), "kind {kind}");
        }
    }

    #[test]
    fn the_card_is_busy_from_the_send_or_the_end_of_the_one_before() {
        // Nothing before: busy from the send, no gap counted.
        assert_eq!(busy_gap(0, 100, 160), (60, 0));
        // The card was still on the one before when this was sent: busy from that one's end, no gap.
        assert_eq!(busy_gap(150, 100, 200), (50, 0));
        // The card finished the one before and stood with nothing queued until the send.
        assert_eq!(busy_gap(100, 130, 180), (50, 30));
        // Found complete at the moment the one before was (a batch): no busy time of its own.
        assert_eq!(busy_gap(180, 130, 180), (0, 0));
    }
}

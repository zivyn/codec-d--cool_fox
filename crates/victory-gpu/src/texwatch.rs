//! TEXIDX2: textures picked by index whose title memory is written after their upload are told of at once
//! (`VICTORY_TEX_WATCH`).
//!
//! The title rewrites resident texture memory in place, and nothing tells us: the texture's staging buffer is filled
//! without asking the write watch or the guards (`VICTORY_TEXTURE_ONCE`), so the only look at it afterwards is the
//! fingerprint of the pass (`draw.rs`, `RECHECK_FRAMES`: five looks, then none), and until a look finds the change the
//! card samples the old bytes (TEXIDX1: about 25,000 such findings a run, 70 % of them 40 to 400 frames after the
//! upload, and a write after the fifth look is never found).
//!
//! Here a slot whose texture was found as it was at a look is armed: its memory is asked about once through
//! [`crate::watch::writes`] (which guards view memory, every view of the pages with it, or reads the kernel's written
//! pages of private memory) and its blocks are watched ([`crate::watch::texblocks`]). From then on the guards and the
//! journal do the telling:
//! - a write through ANY view of the pages faults once, opens the block at all its views and takes its bit
//!   (`watch::open`, `unpublish`), which touches the watched block; an asking that notes a page written touches it too;
//! - each frame the pass takes the touched blocks ([`poll`]), finds the slots that lie there and asks the journal again
//!   (`writes`, which also guards the block anew: the one re-arm of a frame); a page noted after the last asking means
//!   the slot is due again at once, and its upload (which compares the digest of the whole memory with the host copy's,
//!   `texture::unchanged`) brings it up to date in that same pass;
//! - private memory has no fault to tell: its slots are asked about in turns, [`KERNEL_PER_PASS`] a frame.
//!
//! What costs: a write to an armed block faults on a title thread, once for each re-arm. So a slot is armed at its
//! first clean look, not at its upload (a texture streamed once and never touched has paid one ask and no fault), at
//! most [`ARMS_PER_PASS`] arms and [`ASKS_PER_PASS`] asks a frame, and a slot found written again and again in a row is
//! parked (not asked, so not guarded again) for 8, 16, 32 then 64 frames: the fingerprint's looks still run for it.
//! Everything is counted ([`line`]).
//!
//! `VICTORY_TEX_WATCH`: 0 or unset off; 1 every watched texture; 2 view memory only for slots found changed late (the
//! rest only where the kernel keeps written pages, no fault at all). `VICTORY_TEX_WATCH_PARK=0` never parks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};

/// The unit watched: a block of 64 KiB.
const BLOCK: usize = crate::watch::PAGE;
/// Slots armed in one pass at most (each costs an asking, and guards the blocks of view memory).
const ARMS_PER_PASS: u32 = 128;
/// Askings of one pass at most (each re-guards the blocks it finds written).
const ASKS_PER_PASS: usize = 512;
/// Slots armed at their upload (`VICTORY_TEX_WATCH_UPLOAD`): the most blocks one pass arms (each block is a guarded 64 KiB
/// at every view: the guard lock), the most ns it spends asking for it, and the biggest texture armed (4 MiB; a bigger one is
/// left to its looks).
const UPLOAD_BLOCKS_PER_PASS: usize = 256;
const UPLOAD_NS_PER_PASS: u64 = 300_000;
const UPLOAD_MAX_BLOCKS: usize = 64;
/// Slots armed at their upload for `VICTORY_SEEN_DENSE` (MOSAIC9: a big texture whose source was not suspicious): a cap of their
/// own on top of the ones above, so that they cannot take what the blank and noisy sources would have had: slots, blocks and ns
/// a pass.
const DENSE_ARMS_PER_PASS: u32 = 16;
const DENSE_BLOCKS_PER_PASS: usize = 64;
const DENSE_NS_PER_PASS: u64 = 100_000;
/// Slots armed for `VICTORY_SEEN_DENSE` at most, all at once: the oldest is released for a new one (the arms of a chain are
/// released at its end too, [`disarm`]).
const DENSE_ARMED_MOST: usize = 256;
/// Slots on private memory asked about in one pass.
const KERNEL_PER_PASS: usize = 64;
/// Slots armed at most.
const MOST_ARMED: usize = 1 << 17;
/// Events in a row (each within a few frames of the one before) from which a slot is parked.
const HOT_STREAK: u8 = 4;
/// Frames of the first parking; doubled for each event in a row after it, to eight times.
const PARK_FRAMES: u64 = 8;
/// `Armed::asked` while the first asking is made.
const ARMING: u64 = u64::MAX;

/// The mode (see the module).
///
/// Live in the A/B (diagnostics builds): named in `VICTORY_AB` (`VICTORY_TEX_WATCH=2`) the A phases are 0 and the B phases
/// the value given. The slots armed in a B phase stay armed in the A phase after it (their blocks still note a write, the
/// pass does not run), and the next B pass takes what was touched meanwhile, so a flip loses nothing.
pub(crate) fn level() -> u8 {
    crate::ab::live_value!("VICTORY_TEX_WATCH", u8, level_of)
}

fn level_of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1" | "on" | "all") => 1,
        Some("2" | "hot") => 2,
        _ => 0,
    }
}

/// Whether any slot was ever armed (the memory report prints the watch's line then, whichever phase it is).
pub(crate) fn ever() -> bool {
    EVER.load(Relaxed)
}

static EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn parking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_WATCH_PARK").is_none_or(|v| v != "0"))
}

/// What the pass knows of an armed slot.
#[derive(Clone, Copy, Debug)]
struct Armed {
    at: u64,
    len: u64,
    /// The asking number that holds everything the journal knew of its pages when it was last asked.
    asked: u64,
    /// View memory is guarded for it (level 1, or found changed late).
    guard: bool,
    /// Private memory: asked about in turns, no fault tells.
    kernel: bool,
    /// Events in a row, the frame of the last, and the frames it is parked for.
    streak: u8,
    last_event: u64,
    park_len: u64,
    park_until: u64,
}

#[derive(Default)]
struct State {
    slots: HashMap<u32, Armed>,
    /// Block number -> the slots that lie in it.
    by_block: HashMap<usize, Vec<u32>>,
    /// Slots touched and not resolved yet (parked, over the pass's askings, or still being armed).
    pending: Vec<u32>,
    /// Slots on private memory, in the order they were armed, and where the turns are.
    kernel: Vec<u32>,
    cursor: usize,
    /// The frame of the pass and what it armed.
    frame: u64,
    arms: u32,
    /// Of the arms at an upload in that frame: the blocks, and the ns the askings took.
    up_blocks: usize,
    up_ns: u64,
    /// Of the arms of `VICTORY_SEEN_DENSE` in that frame: the slots, the blocks, and the ns.
    dense: (u32, usize, u64),
    /// The slots armed for `VICTORY_SEEN_DENSE`, the oldest first.
    dense_armed: Vec<u32>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

fn lock() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

mod count {
    pub(super) const ARMED: usize = 0;
    pub(super) const LATER: usize = 1;
    pub(super) const NOT: usize = 2;
    pub(super) const REFUSED: usize = 3;
    pub(super) const TOUCHED: usize = 4;
    pub(super) const ASKS: usize = 5;
    pub(super) const FOUND: usize = 6;
    pub(super) const IDLE: usize = 7;
    pub(super) const KERNEL: usize = 8;
    pub(super) const PARKED: usize = 9;
    pub(super) const HELD: usize = 10;
    pub(super) const LOST: usize = 11;
    pub(super) const POLL_NS: usize = 12;
    pub(super) const POLLS: usize = 13;
    pub(super) const ARM_NS: usize = 14;
    pub(super) const N: usize = 15;
}

/// Counters since the start (see [`line`]).
static COUNTS: [AtomicU64; count::N] = [const { AtomicU64::new(0) }; count::N];

fn tally(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// What [`arm`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arm {
    /// The slot is watched (now, or it was).
    Armed,
    /// It cannot be, or not at this level: its looks go on as before.
    Not,
    /// The pass has armed enough slots: look again soon.
    Later,
    /// (`arm_upload`) the slot was armed before, on this memory: nothing done.
    Already,
}

/// The blocks of `[at, at + len)`.
fn blocks_of(at: u64, len: u64) -> std::ops::Range<usize> {
    at as usize / BLOCK..(at as usize).saturating_add(len as usize).div_ceil(BLOCK)
}

/// Forgets slot `index`; the blocks nothing else lies in are not watched any more.
fn remove_locked(st: &mut State, index: u32) {
    let Some(old) = st.slots.remove(&index) else {
        return;
    };
    for block in blocks_of(old.at, old.len) {
        if let Some(slots) = st.by_block.get_mut(&block) {
            slots.retain(|&slot| slot != index);
            if slots.is_empty() {
                st.by_block.remove(&block);
                crate::watch::texblocks::unwatch(block);
            }
        }
    }
    if let Some(at) = st.dense_armed.iter().position(|&slot| slot == index) {
        st.dense_armed.remove(at);
    }
    if old.kernel
        && let Some(at) = st.kernel.iter().position(|&slot| slot == index)
    {
        st.kernel.remove(at);
        if at < st.cursor {
            st.cursor -= 1;
        }
    }
    st.pending.retain(|&slot| slot != index);
}

/// Slot `index`'s texture, whole, was found as it was at a look of the pass at `frame`: from now on a write to its memory
/// is told ([`poll`]). `at` and `len` are its memory. Not for a slot already armed on the same memory.
pub(crate) fn arm(index: u32, at: u64, len: u64, frame: u64) -> Arm {
    arm_at(index, at, len, frame, level(), Upload::No)
}

/// [`arm`] at the upload of a suspicious source (`VICTORY_TEX_WATCH_UPLOAD`, MOSAIC4): whatever `VICTORY_TEX_WATCH` says,
/// as at level 1 (view memory guarded), within the same arms of a pass.
pub(crate) fn arm_upload(index: u32, at: u64, len: u64, frame: u64) -> Arm {
    arm_at(index, at, len, frame, 1, Upload::Suspicious)
}

/// [`arm_upload`] for a texture `VICTORY_SEEN_DENSE` follows (made at its first clean look, not at its upload: a texture still
/// being streamed in would fault on every store): within the caps of its own ([`DENSE_ARMS_PER_PASS`],
/// [`DENSE_BLOCKS_PER_PASS`], [`DENSE_NS_PER_PASS`], [`DENSE_ARMED_MOST`] in all), which the blank and noisy sources' do not
/// count; what the caps charged is given back when the memory turns out not to be watchable.
pub(crate) fn arm_dense(index: u32, at: u64, len: u64, frame: u64) -> Arm {
    arm_at(index, at, len, frame, 1, Upload::Dense)
}

/// What an arm is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Upload {
    /// At a clean look (`arm`).
    No,
    /// A blank or noisy source at its upload.
    Suspicious,
    /// A big source that was neither, at its upload (MOSAIC9).
    Dense,
}

/// What the watch has cost the title's threads and the pass, since the start: the faults on watched blocks (a write that
/// opened one) and the ns spent asking and arming (`arm`, `poll`).
pub(crate) fn cost() -> (u64, u64) {
    (crate::watch::texblocks::seen()[0], COUNTS[count::POLL_NS].load(Relaxed) + COUNTS[count::ARM_NS].load(Relaxed))
}

fn arm_at(index: u32, at: u64, len: u64, frame: u64, level: u8, kind: Upload) -> Arm {
    let upload = kind != Upload::No;
    if level == 0 || len == 0 {
        return Arm::Not;
    }
    let began = std::time::Instant::now();
    let mut charged = 0usize;
    let hot = crate::draw::changed::was_late(index);
    let guard = level == 1 || hot;
    {
        let mut st = lock();
        if st.frame != frame {
            (st.frame, st.arms, st.up_blocks, st.up_ns, st.dense) = (frame, 0, 0, 0, (0, 0, 0));
        }
        if let Some(old) = st.slots.get(&index) {
            if old.at == at && old.len == len && (old.guard || !guard) {
                return if upload { Arm::Already } else { Arm::Armed };
            }
        }
        if st.arms >= ARMS_PER_PASS {
            tally(count::LATER, 1);
            return Arm::Later;
        }
        if upload {
            // By blocks and by time, not by slots: each block is guarded at every view of its pages, under the guard lock the
            // title's threads fault on. A big texture is left to its looks.
            let blocks = blocks_of(at, len).len();
            if blocks > UPLOAD_MAX_BLOCKS {
                tally(count::NOT, 1);
                return Arm::Not;
            }
            if kind == Upload::Dense {
                let (arms, used, ns) = st.dense;
                if arms >= DENSE_ARMS_PER_PASS || used + blocks > DENSE_BLOCKS_PER_PASS || ns > DENSE_NS_PER_PASS {
                    tally(count::LATER, 1);
                    return Arm::Later;
                }
                st.dense = (arms + 1, used + blocks, ns);
                charged = blocks;
            } else {
                if st.up_blocks + blocks > UPLOAD_BLOCKS_PER_PASS || st.up_ns > UPLOAD_NS_PER_PASS {
                    tally(count::LATER, 1);
                    return Arm::Later;
                }
                st.up_blocks += blocks;
            }
        }
        if st.slots.len() >= MOST_ARMED && !st.slots.contains_key(&index) {
            tally(count::REFUSED, 1);
            return Arm::Not;
        }
        st.arms += 1;
        EVER.store(true, Relaxed);
        // (An older entry of the slot, at other memory or unguarded, goes.)
        remove_locked(&mut st, index);
        if kind == Upload::Dense {
            // A new one past the total: the oldest is released.
            if st.dense_armed.len() >= DENSE_ARMED_MOST {
                let oldest = st.dense_armed.remove(0);
                remove_locked(&mut st, oldest);
                crate::mosaic4::SEEN[5].fetch_add(1, Relaxed);
            }
            st.dense_armed.push(index);
        }
        // The blocks are watched before the asking: a write after it touches them.
        let blocks = blocks_of(at, len);
        crate::watch::texblocks::watch(blocks.start, blocks.end);
        for block in blocks {
            st.by_block.entry(block).or_default().push(index);
        }
        st.slots.insert(
            index,
            Armed {
                at,
                len,
                asked: ARMING,
                guard,
                kernel: false,
                streak: 0,
                last_event: 0,
                park_len: 0,
                park_until: 0,
            },
        );
    }
    let (start, end) = (at as usize, (at + len) as usize);
    // The kernel's written pages first (private memory, and memory that is write-watched as it is allocated): no
    // fault ever. What it does not keep is view memory, guarded if the level says so.
    let answer = crate::watch::writes(start, end, false)
        .map(|a| (true, a))
        .or_else(|| {
            if guard {
                crate::watch::writes(start, end, true).map(|a| (false, a))
            } else {
                None
            }
        });
    tally(count::ARM_NS, began.elapsed().as_nanos() as u64);
    let mut st = lock();
    if kind == Upload::Dense {
        st.dense.2 += began.elapsed().as_nanos() as u64;
    } else if upload {
        st.up_ns += began.elapsed().as_nanos() as u64;
    }
    let st = &mut *st;
    match answer {
        Some((kernel, (now, pages))) => {
            let held = pages.iter().map(|&(_, w)| w).max().unwrap_or(0).max(now);
            if let Some(a) = st
                .slots
                .get_mut(&index)
                .filter(|a| a.at == at && a.asked == ARMING)
            {
                (a.asked, a.kernel) = (held, kernel);
                if kernel {
                    st.kernel.push(index);
                }
            }
            tally(count::ARMED, 1);
            Arm::Armed
        }
        None => {
            remove_locked(st, index);
            if kind == Upload::Dense {
                // Not watchable: the caps are given back.
                st.arms = st.arms.saturating_sub(1);
                st.dense.0 = st.dense.0.saturating_sub(1);
                st.dense.1 = st.dense.1.saturating_sub(charged);
            }
            tally(count::NOT, 1);
            Arm::Not
        }
    }
}

/// Slot `index` is not watched any more (its memory went, or the title made it another texture's).
pub(crate) fn disarm(index: u32) {
    if !ever() {
        return;
    }
    remove_locked(&mut lock(), index);
}

/// A slot `VICTORY_SEEN_DENSE` followed is not any more (its chain ended, or it left the dense set): released, unless
/// `VICTORY_TEX_WATCH` arms it for its own reasons.
pub(crate) fn release_dense(index: u32) {
    if !ever() || level() != 0 {
        return;
    }
    let mut st = lock();
    if st.dense_armed.contains(&index) {
        remove_locked(&mut st, index);
        crate::mosaic4::SEEN[5].fetch_add(1, Relaxed);
    }
}

/// What the journal says of a slot's pages, as [`resolve`] needs it: asked about `[start, end)` (guarding, or not), the
/// asking's number and the pages it lists with the asking that last found each written. A test says it with a
/// journal of its own.
type Ask<'a> = dyn FnMut(usize, usize, bool) -> Option<(u64, Vec<(usize, u64)>)> + 'a;

/// The slots whose texture memory was written since they were armed or last found written, at the pass of `frame`: due
/// at once. Takes the blocks touched since the last pass (and the next few slots on private memory) and asks the journal
/// about the slots that lie there.
pub(crate) fn poll(frame: u64) -> Vec<u32> {
    if !polled() {
        return Vec::new();
    }
    resolve(frame, &mut |start, end, guard| {
        crate::watch::writes(start, end, guard)
    })
}

/// Whether the pass asks the watch for notices: `VICTORY_TEX_WATCH`, or a slot may be armed at an upload
/// (`VICTORY_TEX_WATCH_UPLOAD`) or by the dense follow (`VICTORY_SEEN_DENSE`). One answer for [`poll`] and for the queue that
/// takes its notices (`HostHeap::texture_slots_watched`): a guarded block with nobody to hear its faults is cost for nothing.
pub(crate) fn polled() -> bool {
    level() != 0 || crate::mosaic4::watch_upload_on() || crate::mosaic4::seen_dense_on()
}

fn resolve(frame: u64, ask: &mut Ask<'_>) -> Vec<u32> {
    let began = std::time::Instant::now();
    let blocks = crate::watch::texblocks::take_touched();
    let mut work: Vec<(u32, Armed)> = Vec::new();
    {
        let mut st = lock();
        if st.frame != frame {
            (st.frame, st.arms, st.up_blocks, st.up_ns, st.dense) = (frame, 0, 0, 0, (0, 0, 0));
        }
        let mut cand: Vec<u32> = std::mem::take(&mut st.pending);
        for block in &blocks {
            if let Some(slots) = st.by_block.get(block) {
                tally(count::TOUCHED, 1);
                cand.extend(slots.iter().copied());
            }
        }
        let n = st.kernel.len();
        if n > 0 {
            let take = n.min(KERNEL_PER_PASS);
            let cursor = st.cursor;
            cand.extend((0..take).map(|k| st.kernel[(cursor + k) % n]));
            st.cursor = (cursor + take) % n;
        }
        cand.sort_unstable();
        cand.dedup();
        let mut pending = Vec::new();
        for slot in cand {
            let Some(&a) = st.slots.get(&slot) else {
                continue;
            };
            if a.asked == ARMING || a.park_until > frame || work.len() >= ASKS_PER_PASS {
                tally(count::HELD, 1);
                pending.push(slot);
                continue;
            }
            work.push((slot, a));
        }
        st.pending = pending;
    }
    if work.is_empty() {
        tally(count::POLLS, 1);
        tally(count::POLL_NS, began.elapsed().as_nanos() as u64);
        return Vec::new();
    }
    // The askings are made with no lock of ours held (they take the guards' and the journal's).
    let answers: Vec<(u32, Armed, Option<(u64, bool)>)> = work
        .into_iter()
        .map(|(slot, a)| {
            tally(count::ASKS, 1);
            if a.kernel {
                tally(count::KERNEL, 1);
            }
            let answer = ask(a.at as usize, (a.at + a.len) as usize, a.guard && !a.kernel).map(
                |(now, pages)| {
                    let changed = pages.iter().any(|&(_, w)| w > a.asked);
                    (
                        pages.iter().map(|&(_, w)| w).max().unwrap_or(0).max(now),
                        changed,
                    )
                },
            );
            (slot, a, answer)
        })
        .collect();
    let mut found = Vec::new();
    let mut st = lock();
    for (slot, was, answer) in answers {
        match answer {
            None => {
                tally(count::LOST, 1);
                remove_locked(&mut st, slot);
            }
            Some((held, changed)) => {
                let Some(a) = st.slots.get_mut(&slot) else {
                    continue;
                };
                a.asked = a.asked.max(held);
                if !changed {
                    tally(count::IDLE, 1);
                    continue;
                }
                tally(count::FOUND, 1);
                found.push(slot);
                // Written again and again: the next asking (which guards the block again, and faults the title's next
                // write) waits.
                if frame.saturating_sub(was.last_event) <= 2 + was.park_len {
                    a.streak = a.streak.saturating_add(1);
                } else {
                    (a.streak, a.park_len) = (1, 0);
                }
                a.last_event = frame;
                if parking() && a.streak >= HOT_STREAK {
                    a.park_len = PARK_FRAMES << (a.streak - HOT_STREAK).min(3);
                    a.park_until = frame + a.park_len;
                    tally(count::PARKED, 1);
                }
            }
        }
    }
    tally(count::POLLS, 1);
    tally(count::POLL_NS, began.elapsed().as_nanos() as u64);
    found
}

/// The line of the memory report: what is armed, what the watch found and what it cost.
pub(crate) fn line() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let (slots, kernel, blocks) = {
        let st = lock();
        (st.slots.len(), st.kernel.len(), st.by_block.len())
    };
    let [opened, noted] = crate::watch::texblocks::seen();
    format!(
        "VICTORY_TEX_WATCH={}: {slots} slots armed ({kernel} on private memory, {blocks} blocks), since the start {} armed ({} \
         left for the next pass at {ARMS_PER_PASS} a pass, {} not watchable now, {} over the limit); {opened} watched blocks \
         opened by a write (the faults of the title's threads, at most) and {noted} noted written; {} blocks touched under \
         slots, {} askings ({} of private memory, {ASKS_PER_PASS} at most a pass), {} slots found written (due at once), \
         {} askings that found nothing new, {} found written again and again and parked, {} held for a later pass, {} lost \
         (no longer watchable); {} passes, {:.3} ms each, arming {:.3} ms in all",
        level(),
        c[count::ARMED],
        c[count::LATER],
        c[count::NOT],
        c[count::REFUSED],
        c[count::TOUCHED],
        c[count::ASKS],
        c[count::KERNEL],
        c[count::FOUND],
        c[count::IDLE],
        c[count::PARKED],
        c[count::HELD],
        c[count::LOST],
        c[count::POLLS],
        c[count::POLL_NS] as f64 / 1e6 / c[count::POLLS].max(1) as f64,
        c[count::ARM_NS] as f64 / 1e6,
    )
}

/// Serializes the tests that arm slots: the state is the process's.
#[cfg(test)]
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A journal of our own: pages written with the number of the asking that found them.
    struct Fake {
        written: BTreeMap<usize, u64>,
        next: u64,
    }

    impl Fake {
        fn ask(&mut self, start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
            self.next += 1;
            let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
            Some((
                self.next,
                self.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ))
        }

        /// The title wrote the page of `at`: an asking after the write notes it.
        fn write(&mut self, at: usize) {
            self.next += 1;
            self.written.insert(at / BLOCK, self.next);
        }
    }

    /// Memory far from anything else a test uses, a block each.
    const BASE: usize = 0x7d00_0000_0000;

    /// Arms slot `index` on `[at, at + len)` as the journal `fake` knows it, without the real journal (the level is
    /// whatever the process has: the state is filled by hand).
    fn arm_by_hand(index: u32, at: usize, len: usize, kernel: bool, fake: &mut Fake) {
        let asked = fake
            .ask(at, at + len)
            .map(|(now, pages)| pages.iter().map(|p| p.1).max().unwrap_or(0).max(now));
        let mut st = lock();
        remove_locked(&mut st, index);
        let blocks = blocks_of(at as u64, len as u64);
        crate::watch::texblocks::watch(blocks.start, blocks.end);
        for block in blocks {
            st.by_block.entry(block).or_default().push(index);
        }
        st.slots.insert(
            index,
            Armed {
                at: at as u64,
                len: len as u64,
                asked: asked.unwrap(),
                guard: true,
                kernel,
                streak: 0,
                last_event: 0,
                park_len: 0,
                park_until: 0,
            },
        );
        if kernel {
            st.kernel.push(index);
        }
    }

    fn poll_by(frame: u64, fake: &mut Fake) -> Vec<u32> {
        resolve(frame, &mut |s, e, _| fake.ask(s, e))
    }

    /// The faults of the guards touch the block (`texblocks::touched`, from `unpublish`).
    fn touch(at: usize) {
        crate::watch::texblocks::touched(at / BLOCK, true);
    }

    #[test]
    fn a_write_after_the_arming_makes_the_slot_due_in_the_next_pass_and_not_twice() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut fake = Fake {
            written: BTreeMap::new(),
            next: 10,
        };
        let (a, b) = (0xfee0_0001, 0xfee0_0002);
        let (at_a, at_b) = (BASE + 0x10 * BLOCK, BASE + 0x20 * BLOCK);
        arm_by_hand(a, at_a, 3 * BLOCK + 100, false, &mut fake);
        arm_by_hand(b, at_b, 2 * BLOCK, false, &mut fake);
        assert!(poll_by(1, &mut fake).is_empty(), "nothing was written");
        // The title writes the last block of a (through any of its views: the guards touch the block at the one
        // that is armed) and nothing of b.
        fake.write(at_a + 3 * BLOCK + 8);
        touch(at_a + 3 * BLOCK + 8);
        assert_eq!(poll_by(2, &mut fake), [a], "due in the next pass");
        assert!(poll_by(3, &mut fake).is_empty(), "once");
        // Written again: found again.
        fake.write(at_a);
        touch(at_a);
        assert_eq!(poll_by(4, &mut fake), [a]);
        // A touch with nothing written (a remapping that changed no bytes) finds nothing and is counted idle.
        touch(at_b);
        assert!(poll_by(5, &mut fake).is_empty());
        remove_locked(&mut lock(), a);
        remove_locked(&mut lock(), b);
    }

    #[test]
    fn a_write_to_a_slot_on_private_memory_is_found_by_the_turns_with_no_touch() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut fake = Fake {
            written: BTreeMap::new(),
            next: 10,
        };
        let slots: Vec<u32> = (0..3).map(|k| 0xfee0_0100 + k).collect();
        for (k, &slot) in slots.iter().enumerate() {
            arm_by_hand(slot, BASE + (0x100 + 4 * k) * BLOCK, BLOCK, true, &mut fake);
        }
        fake.write(BASE + 0x108 * BLOCK + 5);
        assert_eq!(poll_by(1, &mut fake), [slots[2]]);
        assert!(poll_by(2, &mut fake).is_empty());
        for slot in slots {
            remove_locked(&mut lock(), slot);
        }
    }

    #[test]
    fn a_slot_written_every_frame_is_parked_and_asked_less_and_found_when_the_parking_ends() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut fake = Fake {
            written: BTreeMap::new(),
            next: 10,
        };
        let slot = 0xfee0_0200;
        let at = BASE + 0x200 * BLOCK;
        arm_by_hand(slot, at, BLOCK, false, &mut fake);
        let asks_before = COUNTS[count::ASKS].load(Relaxed);
        let mut found_at = Vec::new();
        for frame in 1..=40u64 {
            fake.write(at);
            touch(at);
            if !poll_by(frame, &mut fake).is_empty() {
                found_at.push(frame);
            }
        }
        let asked = COUNTS[count::ASKS].load(Relaxed) - asks_before;
        // Found at every frame until the streak parks it, then once when each parking ends: far fewer askings
        // (and re-guards, and faults) than the 40 frames.
        assert!(parking(), "VICTORY_TEX_WATCH_PARK=0 is not for the tests");
        assert_eq!(&found_at[..HOT_STREAK as usize], &[1, 2, 3, 4]);
        assert!(asked < 20, "{asked} askings in 40 frames: {found_at:?}");
        assert!(
            found_at.len() >= 6,
            "found again after each parking: {found_at:?}"
        );
        // The slot is not forgotten: a write after the last parking is found at once.
        let frame = 200;
        fake.write(at);
        touch(at);
        assert_eq!(poll_by(frame, &mut fake), [slot]);
        remove_locked(&mut lock(), slot);
    }

    #[test]
    fn the_pass_asks_about_at_most_its_share_and_keeps_the_rest_for_the_next() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut fake = Fake {
            written: BTreeMap::new(),
            next: 10,
        };
        let n = ASKS_PER_PASS + 40;
        let slots: Vec<u32> = (0..n as u32).map(|k| 0xfee1_0000 + k).collect();
        for (k, &slot) in slots.iter().enumerate() {
            arm_by_hand(slot, BASE + (0x1000 + k) * BLOCK, BLOCK, false, &mut fake);
        }
        for k in 0..n {
            let at = BASE + (0x1000 + k) * BLOCK;
            fake.write(at);
            touch(at);
        }
        let first = poll_by(1, &mut fake);
        assert_eq!(
            first.len(),
            ASKS_PER_PASS,
            "no more than the pass's share is asked about"
        );
        let second = poll_by(2, &mut fake);
        assert_eq!(second.len(), 40, "the rest comes in the next pass");
        let mut all: Vec<u32> = first.into_iter().chain(second).collect();
        all.sort_unstable();
        assert_eq!(all, slots, "no slot is lost");
        for slot in slots {
            remove_locked(&mut lock(), slot);
        }
    }

    /// MOSAIC9: the dense arms are bounded in all, not only in rate: past the total the oldest is released for the new one (or,
    /// when the memory is not watchable, what the caps charged is given back); a chain's end releases its arm, and only a dense
    /// one; the notices are polled when only the dense switch is on.
    #[test]
    fn dense_arms_are_bounded_in_all_and_released_and_polled_with_only_their_switch() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _two = crate::mosaic4::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::atomic::Ordering::SeqCst;
        // Polled: the dense switch alone is enough, nothing on is not.
        crate::mosaic4::TEST_FORCE[2].store(2, SeqCst);
        crate::mosaic4::TEST_FORCE[5].store(1, SeqCst);
        assert!(polled());
        crate::mosaic4::TEST_FORCE[5].store(2, SeqCst);
        assert!(!polled(), "nothing asks for notices");
        crate::mosaic4::TEST_FORCE[5].store(0, SeqCst);
        crate::mosaic4::TEST_FORCE[2].store(0, SeqCst);
        // The total.
        let memory = vec![0u8; 4 * BLOCK];
        let at = memory.as_ptr() as u64;
        let frame = 9_000_041;
        let ids: Vec<u32> = (0..DENSE_ARMED_MOST as u32).map(|k| 0xfee2_0000 + k).collect();
        {
            let mut st = lock();
            (st.frame, st.arms, st.up_blocks, st.up_ns, st.dense) = (frame, 0, 0, 0, (0, 0, 0));
            st.dense_armed = ids.clone();
        }
        let fresh = 0xfee3_0000;
        let released = crate::mosaic4::SEEN[5].load(SeqCst);
        match arm_dense(fresh, at, BLOCK as u64, frame) {
            Arm::Armed => {
                let st = lock();
                assert_eq!(st.dense_armed.len(), DENSE_ARMED_MOST, "the total holds");
                assert!(!st.dense_armed.contains(&ids[0]) && st.dense_armed.contains(&fresh), "the oldest went");
                assert!(crate::mosaic4::SEEN[5].load(SeqCst) > released);
            }
            Arm::Not => {
                let st = lock();
                assert_eq!((st.arms, st.dense.0, st.dense.1), (0, 0, 0), "not watchable: the caps are given back");
            }
            other => panic!("{other:?}"),
        }
        remove_locked(&mut lock(), fresh);
        lock().dense_armed.clear();
        // A chain's end releases a dense arm, and only that.
        let (dense_slot, other_slot) = (0xfee3_0001, 0xfee3_0002);
        let mut fake = Fake { written: BTreeMap::new(), next: 10 };
        arm_by_hand(dense_slot, BASE + 0x500 * BLOCK, BLOCK, false, &mut fake);
        arm_by_hand(other_slot, BASE + 0x510 * BLOCK, BLOCK, false, &mut fake);
        EVER.store(true, Relaxed);
        lock().dense_armed.push(dense_slot);
        release_dense(other_slot);
        assert!(lock().slots.contains_key(&other_slot), "one the dense follow did not arm stays");
        release_dense(dense_slot);
        {
            let st = lock();
            assert!(!st.slots.contains_key(&dense_slot) && st.dense_armed.is_empty());
        }
        remove_locked(&mut lock(), other_slot);
    }

    #[test]
    fn a_slot_armed_again_at_other_memory_forgets_the_old_blocks() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut fake = Fake {
            written: BTreeMap::new(),
            next: 10,
        };
        let slot = 0xfee0_0300;
        let (old, new) = (BASE + 0x300 * BLOCK, BASE + 0x340 * BLOCK);
        arm_by_hand(slot, old, BLOCK, false, &mut fake);
        arm_by_hand(slot, new, BLOCK, false, &mut fake);
        fake.write(old);
        touch(old);
        assert!(
            poll_by(1, &mut fake).is_empty(),
            "the old memory is nothing of the slot's"
        );
        fake.write(new);
        touch(new);
        assert_eq!(poll_by(2, &mut fake), [slot]);
        disarm(slot);
        let mut st = lock();
        remove_locked(&mut st, slot);
        assert!(!st.slots.contains_key(&slot));
        assert!(
            !st.by_block.contains_key(&(old / BLOCK)) && !st.by_block.contains_key(&(new / BLOCK))
        );
    }
}

/// With the real journal, view memory and the title's handler: a texture written through the address it is armed at, and
/// through another view of the same pages, is found by the next pass; the faults are counted.
#[cfg(test)]
mod views {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };

    /// A pagefile section mapped twice, both views known to the guards as views of the same pages: the section, and
    /// the two addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        // SAFETY: a fresh pagefile section, mapped twice; the caller closes the handle after unmapping the views.
        unsafe {
            let _map = crate::watch::title_memory_remapping();
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert!(one != 0 && two != 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        for &view in views {
            crate::watch::title_memory_remapped(view, bytes);
            // SAFETY: a view `two_views` mapped.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The test arms a slot by hand with the real asking, as `arm` does when its level is on.
    fn arm_here(index: u32, at: usize, len: usize) {
        let blocks = blocks_of(at as u64, len as u64);
        crate::watch::texblocks::watch(blocks.start, blocks.end);
        let (now, pages) =
            crate::watch::writes(at, at + len, true).expect("view memory is guarded");
        let mut st = lock();
        remove_locked(&mut st, index);
        for block in blocks {
            st.by_block.entry(block).or_default().push(index);
        }
        let asked = pages.iter().map(|p| p.1).max().unwrap_or(0).max(now);
        st.slots.insert(
            index,
            Armed {
                at: at as u64,
                len: len as u64,
                asked,
                guard: true,
                kernel: false,
                streak: 0,
                last_event: 0,
                park_len: 0,
                park_until: 0,
            },
        );
    }

    /// Arming at an upload is capped by blocks (and a big texture is left to its looks), not by slots.
    #[test]
    fn arming_at_an_upload_is_capped_by_blocks_and_a_big_texture_is_left_alone() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let memory = vec![0u8; 80 * BLOCK];
        let at = memory.as_ptr() as u64;
        let frame = 9_000_001;
        // (The pass's time cap is a clock: a slow machine must not make it the reason a fourth one waits.)
        let no_time_spent = || lock().up_ns = 0;
        // Over 64 blocks: not armed at an upload, whatever the pass has done.
        assert_eq!(arm_upload(0xfee0_0600, at, (70 * BLOCK) as u64, frame), Arm::Not);
        // 60 or 61 blocks each: four fit in the 256 of the pass (whether or not the memory is watchable), the fifth waits.
        for k in 0..4 {
            no_time_spent();
            let kind = arm_upload(0xfee0_0610 + k, at, (60 * BLOCK) as u64, frame);
            assert!(matches!(kind, Arm::Armed | Arm::Not), "{k}: {kind:?}");
        }
        no_time_spent();
        assert_eq!(arm_upload(0xfee0_0620, at, (60 * BLOCK) as u64, frame), Arm::Later);
        // The next pass has a new allowance.
        no_time_spent();
        let again = arm_upload(0xfee0_0620, at, (60 * BLOCK) as u64, frame + 1);
        assert!(matches!(again, Arm::Armed | Arm::Not), "{again:?}");
        for k in 0..4 {
            disarm(0xfee0_0610 + k);
        }
        disarm(0xfee0_0620);
    }

    /// The pass's time cap at an upload, on the state alone (FLAKE8): the cap is what the pass has spent asking (`up_ns`), more
    /// than `UPLOAD_NS_PER_PASS` makes the next one wait, and the new pass starts from nothing. The test says how much the pass
    /// spent instead of spending it on the clock (the test above must not depend on the clock, and this one pins what it
    /// leaves out).
    #[test]
    fn an_upload_pass_that_spent_its_time_asking_makes_the_next_arming_wait_and_a_new_pass_does_not() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let memory = vec![0u8; 4 * BLOCK];
        let at = memory.as_ptr() as u64;
        let frame = 9_000_011;
        let slots = [0xfee0_0630, 0xfee0_0631, 0xfee0_0632, 0xfee0_0633];
        let set = |ns: u64| lock().up_ns = ns;
        // The first arming begins the pass (its frame is new, what the state held is cleared).
        let kind = arm_upload(slots[0], at, BLOCK as u64, frame);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "{kind:?}");
        // At the cap exactly: still within it.
        set(UPLOAD_NS_PER_PASS);
        let kind = arm_upload(slots[1], at, BLOCK as u64, frame);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "at the cap: {kind:?}");
        // Over it: waits, and the state says nothing was armed.
        set(UPLOAD_NS_PER_PASS + 1);
        let blocks = lock().up_blocks;
        assert_eq!(arm_upload(slots[2], at, BLOCK as u64, frame), Arm::Later);
        assert_eq!(lock().up_blocks, blocks, "a waiting one takes no blocks");
        // The next pass starts from nothing.
        set(UPLOAD_NS_PER_PASS + 1);
        let kind = arm_upload(slots[2], at, BLOCK as u64, frame + 1);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "{kind:?}");
        for slot in slots {
            disarm(slot);
        }
    }

    /// MOSAIC9 (`VICTORY_SEEN_DENSE`): the arms at the upload of a big texture that was not suspicious have caps of their own
    /// (slots, blocks, ns a pass), on the state alone: reaching one makes the next wait, none of it is taken from what the blank
    /// and noisy sources may arm in the pass, and a new pass starts from nothing.
    #[test]
    fn dense_arms_have_caps_of_their_own_that_the_blank_ones_do_not_pay() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let memory = vec![0u8; 4 * BLOCK];
        let at = memory.as_ptr() as u64;
        let frame = 9_000_021;
        let slots = [0xfee0_0640, 0xfee0_0641, 0xfee0_0642, 0xfee0_0643];
        // The first arming begins the pass.
        let kind = arm_dense(slots[0], at, BLOCK as u64, frame);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "{kind:?}");
        let blank_before = lock().up_blocks;
        for cap in [(DENSE_ARMS_PER_PASS, 0, 0), (0, DENSE_BLOCKS_PER_PASS, 0), (0, 0, DENSE_NS_PER_PASS + 1)] {
            lock().dense = cap;
            assert_eq!(arm_dense(slots[1], at, BLOCK as u64, frame), Arm::Later, "{cap:?}");
        }
        assert_eq!(lock().up_blocks, blank_before, "a dense arm takes none of the blank ones' blocks");
        // The blank ones' own allowance is untouched by the dense one's being spent.
        lock().dense = (DENSE_ARMS_PER_PASS, DENSE_BLOCKS_PER_PASS, DENSE_NS_PER_PASS + 1);
        let kind = arm_upload(slots[2], at, BLOCK as u64, frame);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "a blank source still arms: {kind:?}");
        // The next pass starts from nothing.
        let kind = arm_dense(slots[1], at, BLOCK as u64, frame + 1);
        assert!(matches!(kind, Arm::Armed | Arm::Not), "{kind:?}");
        // A texture over the biggest one armed at an upload is left to its looks, dense or not.
        assert_eq!(arm_dense(slots[3], at, ((UPLOAD_MAX_BLOCKS + 1) * BLOCK) as u64, frame + 2), Arm::Not);
        for slot in slots {
            disarm(slot);
        }
    }

    /// MOSAIC4 (`VICTORY_TEX_WATCH_UPLOAD`): a slot armed at its upload is told of a write through an alias with
    /// `VICTORY_TEX_WATCH` off.
    #[test]
    fn a_slot_armed_at_its_upload_is_told_of_a_write_with_the_watch_off() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _two = crate::mosaic4::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 3 * BLOCK;
        let (section, main, alias) = two_views(SIZE);
        let slot = 0xfee0_0500;
        crate::mosaic4::TEST_FORCE[2].store(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(arm_upload(slot, main as u64, SIZE as u64, 1), Arm::Armed);
        assert!(poll(1).is_empty(), "nothing written yet");
        // SAFETY: the view is read-write once the handler has opened it.
        unsafe { ((alias + BLOCK + 24) as *mut u8).write(2) };
        assert_eq!(poll(2), [slot], "told by the watch, through an alias");
        assert!(cost().0 > 0, "the fault was counted");
        crate::mosaic4::TEST_FORCE[2].store(2, std::sync::atomic::Ordering::SeqCst);
        assert!(poll(3).is_empty(), "off: no pass");
        crate::mosaic4::TEST_FORCE[2].store(0, std::sync::atomic::Ordering::SeqCst);
        disarm(slot);
        drop_views(section, &[main, alias], SIZE);
    }

    #[test]
    fn a_write_through_the_main_address_or_through_an_alias_is_found_in_the_next_pass() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 3 * BLOCK;
        let (section, main, alias) = two_views(SIZE);
        let slot = 0xfee0_0400;
        arm_here(slot, main, SIZE);
        assert!(
            resolve(1, &mut |s, e, g| crate::watch::writes(s, e, g)).is_empty(),
            "nothing written yet"
        );
        let faults = crate::watch::texblocks::seen()[0];
        // Through the address it is armed at.
        // SAFETY: the view is read-write once the handler has opened it.
        unsafe { ((main + 16) as *mut u8).write(1) };
        assert_eq!(
            resolve(2, &mut |s, e, g| crate::watch::writes(s, e, g)),
            [slot],
            "main address"
        );
        assert!(
            crate::watch::texblocks::seen()[0] > faults,
            "the fault was counted"
        );
        assert!(
            resolve(3, &mut |s, e, g| crate::watch::writes(s, e, g)).is_empty(),
            "found once"
        );
        // Through the alias: the same pages at another address.
        // SAFETY: as above.
        unsafe { ((alias + BLOCK + 24) as *mut u8).write(2) };
        assert_eq!(
            resolve(4, &mut |s, e, g| crate::watch::writes(s, e, g)),
            [slot],
            "alias"
        );
        // And again through the alias, last block, and through the alias at the first block the main address wrote:
        // the asking of each pass put the guard back.
        // SAFETY: as above.
        unsafe { ((alias + 2 * BLOCK + 40) as *mut u8).write(3) };
        assert_eq!(
            resolve(5, &mut |s, e, g| crate::watch::writes(s, e, g)),
            [slot],
            "alias again"
        );
        // SAFETY: as above.
        unsafe { ((alias + 32) as *mut u8).write(4) };
        assert_eq!(
            resolve(6, &mut |s, e, g| crate::watch::writes(s, e, g)),
            [slot],
            "alias at a block that was found written before"
        );
        // A frame with no write finds nothing: the guards are back and the title's threads have not faulted again.
        assert!(resolve(7, &mut |s, e, g| crate::watch::writes(s, e, g)).is_empty());
        remove_locked(&mut lock(), slot);
        drop_views(section, &[main, alias], SIZE);
    }
}

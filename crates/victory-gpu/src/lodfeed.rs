//! The levels of detail the shaders sample at, read back, and the floors they set (VRAM4).
//!
//! Shaders translated with `VICTORY_LOD_FEEDBACK=1` note, in the frames of a *window*, the least level of detail
//! each texture slot was sampled at into one buffer of the card (`victory_shader::emit::SLOT_LOD_FEEDBACK`, a dword
//! a heap slot, eighths of a level, `0xFFFFFFFF`: not sampled). Here:
//!
//! - [`tick`], once a frame: one frame in [`every`] opens a window ([`window_word`] is 1 in the lists recorded in
//!   it); two frames later it is closed, and when the submissions begun by then have run, a thread of ours
//!   ([`harvest`]) copies the buffer to a read-back buffer, refills it with `0xFFFFFFFF` (a copy from an upload
//!   buffer of ones), waits for them, and reads what was noted;
//! - the notes of heap slots become notes of placed textures (`descriptor::host::placed_slots`: the slot's view
//!   starts at a level of the title; the host's view starts at the first level with memory,
//!   `tiles::view_first`) in levels of the texture, the least of any of its slots, kept for the last
//!   [`HISTORY`] windows;
//! - with `VICTORY_TEXTURE_MINLOD=1` the texture pass (`tiles::pass`) asks [`decide`] about each texture it looks at
//!   ([`verdict`], the rule): after [`MIN_SEEN`] windows in which the texture was sampled and none at a level
//!   within the margin of the floor above level 0 it moves the floor up (the levels below go back to the pool);
//!   when a window finds a sample within the margin of the floor it moves it down at once, and the texture is
//!   uploaded again.
//!
//! A texture whose host copy is whole (not made level by level) is judged as one with floor 0 when a window is
//! read ([`whole_floors`]); the one the rule would raise a floor of is made again level by level starting at its
//! floor (`resource::remake_with_floor`), which is what brings the 1.6 GB the 64 MB blocks hold into reach.
//!
//! A texture no note names is never judged: shaders that pick textures in a way the translation cannot note (a
//! texture chosen by control flow) say nothing, and silence is no proof (`crate::priority` has the same rule).
//! Without the second switch only the line of the census is made (what the shaders sample at, how many textures
//! could give how much): the measurement the rows of the pilot begin with.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::host;

/// The translation notes levels (`VICTORY_LOD_FEEDBACK=1`).
pub(crate) fn on() -> bool {
    victory_shader::emit::lod_feedback()
}

/// The floors are set too (`VICTORY_TEXTURE_MINLOD=1`, with the translation on).
pub(crate) fn acting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var("VICTORY_TEXTURE_MINLOD").is_ok_and(|v| v.trim() == "1"))
}

fn number(name: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, |n| n.clamp(least, most))
}

/// Frames between two windows (`VICTORY_MINLOD_EVERY`, 16).
pub(crate) fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_MINLOD_EVERY", 16, 4, 600))
}

/// Levels kept above what was seen sampled (`VICTORY_MINLOD_MARGIN`, 2): the level of detail a sample is noted at is
/// the sampler's before its anisotropic choice, which reaches more detailed levels along a slanted surface.
pub(crate) fn margin() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_MINLOD_MARGIN", 2, 0, 6) as u32)
}

/// The most levels a floor takes away from a texture.
pub(crate) const MAX_FLOOR: u32 = 3;
/// Windows the notes of a texture are kept for.
pub(crate) const HISTORY: u64 = 6;
/// Windows in which a texture must have been sampled before a floor is raised.
pub(crate) const MIN_SEEN: usize = 4;

/// What the rule says of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Keep,
    /// The floor goes up to this level.
    Demote(u32),
    /// The floor goes down to this level.
    Promote(u32),
}

/// The rule, pure. `notes`: (window, least level sampled in it) of a texture; `now`: the newest window; `floor`:
/// the level the texture is given tiles from; `most`: the highest a floor may be. Down at once: the newest note
/// is within `margin` of the floor (the floor is above level 0 and a sample reached it or came within the margin:
/// what was cut is needed). Up with patience: at least [`MIN_SEEN`] of the last [`HISTORY`] windows noted it and
/// the least level of them all, less the margin, is above the floor.
pub(crate) fn verdict(notes: &[(u64, u8)], now: u64, floor: u32, margin: u32, most: u32) -> Verdict {
    let recent: Vec<(u64, u8)> = notes.iter().copied().filter(|&(w, _)| w + HISTORY > now).collect();
    if floor > 0
        && let Some(&(_, newest)) = recent.iter().max_by_key(|n| n.0)
        && u32::from(newest) < floor + margin
    {
        return Verdict::Promote(u32::from(newest).saturating_sub(margin));
    }
    if recent.len() >= MIN_SEEN {
        let seen = recent.iter().map(|n| u32::from(n.1)).min().unwrap_or(0);
        let target = seen.saturating_sub(margin).min(most);
        if target > floor {
            return Verdict::Demote(target);
        }
    }
    Verdict::Keep
}

/// What the windows saw of one texture.
#[derive(Default)]
struct Entry {
    /// (window, least level) of the last [`HISTORY`] windows that noted it.
    notes: Vec<(u64, u8)>,
    /// Notes of windows up to this one are not taken: the floor moved, and they were made at the views of before.
    ignore_until: u64,
}

/// By the start of the texture's title memory.
static LEVELS: Mutex<BTreeMap<u64, Entry>> = Mutex::new(BTreeMap::new());

/// Windows recorded so far.
static WINDOWS: AtomicU64 = AtomicU64::new(0);

/// Since the start: windows read, floors raised, floors lowered (levels given back), slots noted, microseconds of
/// the threads that read, the most slots one window noted, textures noted (a texture each window it is noted in),
/// whole host copies made again level by level for a floor, and their bytes.
pub(crate) static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Records the least levels (`per_texture`: the start of the texture and its level) of window `window`.
fn record(window: u64, per_texture: &BTreeMap<u64, u8>) {
    let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    for (&start, &level) in per_texture {
        let entry = levels.entry(start).or_default();
        if window <= entry.ignore_until {
            continue;
        }
        entry.notes.push((window, level));
        let from = entry.notes.len().saturating_sub(HISTORY as usize);
        entry.notes.drain(..from);
    }
    // What nothing noted for a long time is forgotten with the texture.
    if levels.len() > 1 << 16 {
        levels.retain(|_, e| e.notes.last().is_some_and(|n| n.0 + 4 * HISTORY > window));
    }
}

/// Whether one of the last `windows` windows noted the texture at `start` as sampled (only with
/// `VICTORY_LOD_FEEDBACK=1`; else never): the texture is on screen, or was a moment ago.
pub(crate) fn seen_within(start: u64, windows: u64) -> bool {
    if STATE.load(Ordering::Relaxed) == OFF {
        return false;
    }
    let now = WINDOWS.load(Ordering::Relaxed);
    LEVELS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&start)
        .is_some_and(|entry| entry.notes.last().is_some_and(|note| note.0 + windows > now))
}

/// The starts of the textures one of the last `windows` windows noted as sampled (only with `VICTORY_LOD_FEEDBACK=1`; else
/// none): what [`seen_within`] says of each, for a caller that wants them all (`crate::roomprio`).
pub(crate) fn seen_starts(windows: u64) -> Vec<u64> {
    if STATE.load(Ordering::Relaxed) == OFF {
        return Vec::new();
    }
    let now = WINDOWS.load(Ordering::Relaxed);
    LEVELS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(_, entry)| entry.notes.last().is_some_and(|note| note.0 + windows > now))
        .map(|(&start, _)| start)
        .collect()
}

/// What to do with the texture at `start`, whose floor is `floor` (highest `most`): `gain(target)` is the bytes of
/// tiles a floor of `target` gives back, a floor that gives back less than [`MIN_GAIN`] is not set. The notes of a
/// texture the rule moves the floor of are forgotten, and the notes of the window being read and the next are not
/// taken (they were made at the views of before).
pub(crate) fn decide(start: u64, floor: u32, most: u32, gain: impl Fn(u32) -> u64) -> Verdict {
    let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = levels.get_mut(&start) else {
        return Verdict::Keep;
    };
    let now = WINDOWS.load(Ordering::Relaxed);
    let said = verdict(&entry.notes, now, floor, margin(), most);
    match said {
        Verdict::Demote(target) if gain(target) < MIN_GAIN => Verdict::Keep,
        Verdict::Demote(_) | Verdict::Promote(_) => {
            entry.notes.clear();
            entry.ignore_until = now + 2;
            said
        }
        Verdict::Keep => said,
    }
}

/// The least bytes of tiles a floor must give back to be set: a texture of a few tiles is left whole.
pub(crate) const MIN_GAIN: u64 = 256 << 10;

// The state of the window, one thread at a time takes each step.
const OFF: u8 = 0;
const STARTING: u8 = 1;
const IDLE: u8 = 2;
const OPEN: u8 = 3;
const CLOSED: u8 = 4;
const READING: u8 = 5;
const FAILED: u8 = 6;

static STATE: AtomicU8 = AtomicU8::new(OFF);
/// The frame whose lists have the window open, while the state is [`OPEN`].
static OPEN_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The frame from which the next window may open.
static NEXT_FRAME: AtomicU64 = AtomicU64::new(0);
/// The submissions begun when the window was closed.
static CLOSED_AT: AtomicU64 = AtomicU64::new(0);
/// The GPU address of the buffer the shaders write (0: not made yet).
static BUFFER_VA: AtomicU64 = AtomicU64::new(0);

/// The user-data dword `victory_shader::emit::USER_LOD_WINDOW` of a list recorded now: 1 in the frame a window is
/// open, else 0.
pub(crate) fn window_word() -> u32 {
    u32::from(STATE.load(Ordering::Acquire) == OPEN && OPEN_FRAME.load(Ordering::Relaxed) == crate::frame::current())
}

/// The address of the buffer for a shader that notes levels, once it is made (a root view nothing sets is address
/// 0, which a note stored there would lose the card with: until it is made no window opens, and a shader writes
/// only in one).
pub(crate) fn buffer_address() -> Option<u64> {
    Some(BUFFER_VA.load(Ordering::Acquire)).filter(|&va| va != 0)
}

/// Once a frame (the texture pass): moves the window along.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    match STATE.load(Ordering::Acquire) {
        OFF => {
            if STATE.compare_exchange(OFF, STARTING, Ordering::AcqRel, Ordering::Relaxed).is_ok()
                && std::thread::Builder::new().name("lod feedback".into()).spawn(start).is_err()
            {
                STATE.store(FAILED, Ordering::Release);
            }
        }
        IDLE if frame >= NEXT_FRAME.load(Ordering::Relaxed) && frame > 0 => {
            OPEN_FRAME.store(frame, Ordering::Relaxed);
            NEXT_FRAME.store(frame + every(), Ordering::Relaxed);
            STATE.store(OPEN, Ordering::Release);
        }
        OPEN if frame > OPEN_FRAME.load(Ordering::Relaxed) + 1 => {
            CLOSED_AT.store(crate::host::submissions().0, Ordering::Relaxed);
            STATE.store(CLOSED, Ordering::Release);
        }
        CLOSED if crate::host::submissions().1 >= CLOSED_AT.load(Ordering::Relaxed) => {
            if STATE.compare_exchange(CLOSED, READING, Ordering::AcqRel, Ordering::Relaxed).is_ok()
                && std::thread::Builder::new().name("lod feedback".into()).spawn(harvest).is_err()
            {
                STATE.store(FAILED, Ordering::Release);
            }
        }
        _ => {}
    }
}

/// What the card has of ours: the buffer the shaders write, the buffer of ones it is refilled from, the one it is
/// read back in.
struct Gpu {
    buffer: ID3D12Resource,
    ones: ID3D12Resource,
    readback: ID3D12Resource,
    bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded; the mapping of `ones` is not kept.
unsafe impl Send for Gpu {}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

fn failed(what: &str, why: impl std::fmt::Display) {
    tracing::warn!("lod feedback: {what}: {why}; the window is not opened again");
    STATE.store(FAILED, Ordering::Release);
}

/// Records and runs one command list on the queue of ours, and waits for it.
fn run_list(record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<(), String> {
    let host = host().ok_or("no host")?;
    let wrong = |e: windows::core::Error| e.to_string();
    // SAFETY: plain object creation; the list names buffers that outlive its run (they are kept in `GPU`).
    unsafe {
        let allocator: ID3D12CommandAllocator =
            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(wrong)?;
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).map_err(wrong)?;
        record(&list);
        list.Close().map_err(wrong)?;
        let sent: ID3D12CommandList = list.cast().map_err(wrong)?;
        host.queue().ExecuteCommandLists(&[Some(sent)]);
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(wrong)?;
        host.queue().Signal(&fence, 1).map_err(wrong)?;
        let began = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            if began.elapsed() > std::time::Duration::from_secs(10) {
                return Err("the copy did not finish in ten seconds".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    Ok(())
}

/// Makes the buffers and fills the shaders' with ones (`0xFFFFFFFF`: not sampled); then the first window may open.
fn start() {
    let Some(host) = host() else {
        return failed("no host", "");
    };
    let bytes = u64::from(victory_shader::emit::LOD_FEEDBACK_COUNT) * 4;
    let (Some(buffer), Some((ones, data)), Some(readback)) =
        (host.uav_buffer(bytes), host.upload_buffer(bytes), host.read_back_buffer(bytes))
    else {
        return failed("the buffers", "the card gave none");
    };
    // SAFETY: the mapping of the upload buffer holds `bytes` bytes.
    unsafe { std::ptr::write_bytes(data, 0xFF, bytes as usize) };
    let gpu = Gpu { buffer, ones, readback, bytes };
    let filled = run_list(|list| {
        // SAFETY: the list is open, the buffers are live.
        unsafe { list.CopyBufferRegion(&gpu.buffer, 0, &gpu.ones, 0, gpu.bytes) };
    });
    if let Err(why) = filled {
        return failed("filling the buffer", why);
    }
    // SAFETY: a live buffer.
    let va = unsafe { gpu.buffer.GetGPUVirtualAddress() };
    *GPU.lock().unwrap_or_else(|e| e.into_inner()) = Some(gpu);
    BUFFER_VA.store(va, Ordering::Release);
    tracing::info!(
        "lod feedback: the buffer of {} MB is ready; a window of one frame in {} frames, margin {} levels, floors {}",
        bytes >> 20,
        every(),
        margin(),
        if acting() { "set (VICTORY_TEXTURE_MINLOD=1)" } else { "not set (only noted)" }
    );
    STATE.store(IDLE, Ordering::Release);
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    crate::host::transition(resource, before, after)
}

/// Reads what the window noted, gives the buffer back to the shaders full of ones, and records the levels.
fn harvest() {
    let began = std::time::Instant::now();
    let notes = {
        let gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = gpu.as_ref() else {
            return failed("the buffer is gone", "");
        };
        let copied = run_list(|list| {
            // SAFETY: the list is open, the buffers are live.
            unsafe {
                list.ResourceBarrier(&[transition(&gpu.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&gpu.readback, 0, &gpu.buffer, 0, gpu.bytes);
                list.ResourceBarrier(&[transition(
                    &gpu.buffer,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.CopyBufferRegion(&gpu.buffer, 0, &gpu.ones, 0, gpu.bytes);
                list.ResourceBarrier(&[transition(&gpu.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
        });
        if let Err(why) = copied {
            return failed("reading the buffer", why);
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer the copy has finished writing.
        if let Err(e) = unsafe { gpu.readback.Map(0, None, Some(&mut p)) } {
            return failed("mapping the read-back buffer", e);
        }
        // SAFETY: `bytes` bytes of dwords at the mapping, unmapped below.
        let words = unsafe { std::slice::from_raw_parts(p.cast::<u32>(), (gpu.bytes / 4) as usize) };
        let notes = notes_of(words);
        // SAFETY: as above; nothing was written.
        unsafe { gpu.readback.Unmap(0, Some(&D3D12_RANGE::default())) };
        notes
    };
    let window = WINDOWS.load(Ordering::Relaxed) + 1;
    let per_texture = textures_of(&notes);
    record(window, &per_texture);
    WINDOWS.store(window, Ordering::Relaxed);
    if acting() {
        whole_floors(&per_texture);
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(notes.len() as u64, Ordering::Relaxed);
    STATS[4].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    STATS[5].fetch_max(notes.len() as u64, Ordering::Relaxed);
    STATS[6].fetch_add(per_texture.len() as u64, Ordering::Relaxed);
    STATE.store(IDLE, Ordering::Release);
}

/// Copies made again level by level for one floor at most this many times: a copy the card will not cut into
/// tiles comes back whole, and the rule would ask again.
const REMAKES: u8 = 2;

/// The textures a window noted whose host copy is whole (the 64 MB blocks hold 1.6 GB of them in the fluid mode,
/// where the textures made level by level hold 0.6 to 1.2 GB): the rule judges them as a texture with floor 0, and
/// the one it would raise a floor of is made again level by level, starting at the floor
/// (`resource::remake_with_floor`; the slots go on showing the old copy until the new one is filled).
fn whole_floors(per_texture: &BTreeMap<u64, u8>) {
    static MADE: Mutex<BTreeMap<u64, u8>> = Mutex::new(BTreeMap::new());
    for &start in per_texture.keys() {
        if crate::resource::copy_is_tiled(start) != Some(false) {
            continue;
        }
        if MADE.lock().unwrap_or_else(|e| e.into_inner()).get(&start).is_some_and(|&n| n >= REMAKES) {
            continue;
        }
        let gain = |target: u32| crate::resource::bytes_below_level(start, target).unwrap_or(0);
        if let Verdict::Demote(target) = decide(start, 0, MAX_FLOOR, gain) {
            let bytes = crate::resource::remake_with_floor(start, target);
            if bytes > 0 {
                *MADE.lock().unwrap_or_else(|e| e.into_inner()).entry(start).or_insert(0) += 1;
                STATS[1].fetch_add(1, Ordering::Relaxed);
                STATS[7].fetch_add(1, Ordering::Relaxed);
                STATS[8].fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }
}

/// The slots a window noted and the eighths of a level they were sampled at, from the buffer's dwords.
pub(crate) fn notes_of(words: &[u32]) -> Vec<(u32, u32)> {
    let mut notes = Vec::new();
    for (n, eight) in words.chunks(8).enumerate() {
        if eight.iter().all(|&w| w == u32::MAX) {
            continue;
        }
        for (k, &w) in eight.iter().enumerate() {
            if w != u32::MAX {
                notes.push(((n * 8 + k) as u32, w));
            }
        }
    }
    notes
}

/// The least level noted at any slot of each placed texture made level by level, by the start of its memory.
fn textures_of(notes: &[(u32, u32)]) -> BTreeMap<u64, u8> {
    let slots: Vec<u32> = notes.iter().map(|n| n.0).collect();
    let eighths: std::collections::HashMap<u32, u32> = notes.iter().copied().collect();
    let mut per_texture: BTreeMap<u64, u8> = BTreeMap::new();
    for (slot, start, title_first) in crate::descriptor::host::placed_slots(&slots) {
        // A copy made level by level starts its view at the first level with memory; a whole one at the title's.
        let first = match crate::tiles::view_first(start, title_first) {
            Some(first) => first,
            None if crate::resource::copy_is_tiled(start) == Some(false) => title_first,
            None => continue,
        };
        let level = level_of(first, eighths.get(&slot).copied().unwrap_or(0));
        per_texture.entry(start).and_modify(|least| *least = (*least).min(level)).or_insert(level);
    }
    per_texture
}

/// The level of the texture a sample at `eighths` of a level from the view that begins at `first` reached.
pub(crate) fn level_of(first: u32, eighths: u32) -> u8 {
    (first + eighths / 8).min(15) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_floor_goes_up_after_enough_windows_with_the_margin_and_never_past_the_most() {
        // Sampled at level 5 and beyond in four windows: the margin of 2 leaves 3.
        let notes: Vec<(u64, u8)> = (1..=4).map(|w| (w, 5)).collect();
        assert_eq!(verdict(&notes, 4, 0, 2, 3), Verdict::Demote(3));
        // Never past the most a floor may be.
        let far: Vec<(u64, u8)> = (1..=4).map(|w| (w, 9)).collect();
        assert_eq!(verdict(&far, 4, 0, 2, 3), Verdict::Demote(3));
        assert_eq!(verdict(&far, 4, 0, 2, 1), Verdict::Demote(1));
        // Three windows are not enough, nor is silence.
        assert_eq!(verdict(&notes[..3], 3, 0, 2, 3), Verdict::Keep);
        assert_eq!(verdict(&[], 10, 0, 2, 3), Verdict::Keep);
        // The least of the windows counts: one that reached level 2 allows no more than a floor of 0.
        let mut mixed = notes.clone();
        mixed[1].1 = 2;
        assert_eq!(verdict(&mixed, 4, 0, 2, 3), Verdict::Keep);
        // Sampled at level 0 ever so briefly: no floor.
        mixed[2].1 = 0;
        assert_eq!(verdict(&mixed, 4, 0, 2, 3), Verdict::Keep);
        // Windows that are too old do not count.
        assert_eq!(verdict(&notes, 4 + HISTORY, 0, 2, 3), Verdict::Keep);
        // Where the floor already is, nothing moves.
        assert_eq!(verdict(&notes, 4, 3, 2, 3), Verdict::Keep);
    }

    #[test]
    fn a_floor_comes_down_at_once_when_a_sample_comes_within_the_margin_of_it() {
        // Floor 3, margin 2: samples at level 5 and up leave it; 4 and under bring it down to 2 and under.
        let calm: Vec<(u64, u8)> = (1..=4).map(|w| (w, 5)).collect();
        assert_eq!(verdict(&calm, 4, 3, 2, 3), Verdict::Keep);
        let mut seen = calm.clone();
        seen.push((5, 4));
        assert_eq!(verdict(&seen, 5, 3, 2, 3), Verdict::Promote(2));
        // A sample at the floor (the sampler's clamp: it wanted more) is the strongest: down by the margin.
        seen.push((6, 3));
        assert_eq!(verdict(&seen, 6, 3, 2, 3), Verdict::Promote(1));
        // All the way to 0, never below.
        seen.push((7, 0));
        assert_eq!(verdict(&seen, 7, 3, 2, 3), Verdict::Promote(0));
        // Without a floor there is nothing to give back: the demotion rule alone speaks.
        assert_eq!(verdict(&seen, 7, 0, 2, 3), Verdict::Keep);
        // Only the newest note brings it down: an old low note is not news.
        let old_low = vec![(1, 0u8), (2, 6), (3, 6), (4, 6)];
        assert_eq!(verdict(&old_low, 4, 3, 2, 3), Verdict::Keep);
    }

    #[test]
    fn the_rule_settles_where_the_samples_say_without_going_back_and_forth() {
        // A texture sampled at level 4.9 (so noted as 4 from a view at level `floor`): the floor settles at the
        // noted level less the margin whichever side it starts from, and stays there.
        let level = 4u32;
        let mut floor = 0u32;
        for step in 1..=20u64 {
            let notes: Vec<(u64, u8)> = (step.saturating_sub(HISTORY - 1)..=step).map(|w| (w, level as u8)).collect();
            floor = match verdict(&notes, step, floor, 2, 3) {
                Verdict::Keep => floor,
                Verdict::Demote(f) | Verdict::Promote(f) => f,
            };
        }
        assert_eq!(floor, 2);
        // Too high a floor comes down to it in one step.
        let notes = [(10u64, 4u8)];
        assert_eq!(verdict(&notes, 10, 3, 2, 3), Verdict::Promote(2));
    }

    #[test]
    fn the_buffer_is_read_for_the_dwords_that_were_noted() {
        let mut words = vec![u32::MAX; 64];
        words[0] = 16;
        words[9] = 3;
        words[63] = 0;
        assert_eq!(notes_of(&words), [(0, 16), (9, 3), (63, 0)]);
        assert!(notes_of(&[u32::MAX; 24]).is_empty());
        // A length that is no multiple of eight.
        assert_eq!(notes_of(&[u32::MAX, 5, u32::MAX]), [(1, 5)]);
    }

    #[test]
    fn a_level_is_the_view_first_level_plus_whole_levels_and_stays_in_the_chain() {
        assert_eq!(level_of(0, 0), 0);
        assert_eq!(level_of(0, 7), 0);
        assert_eq!(level_of(0, 8), 1);
        assert_eq!(level_of(2, 20), 4);
        assert_eq!(level_of(3, 8 * 15), 15);
    }

    #[test]
    fn decide_forgets_the_notes_when_it_moves_a_floor_and_takes_no_notes_of_the_window_in_flight() {
        let start = 0x7777_0000_0000u64;
        let per = BTreeMap::from([(start, 6u8)]);
        let was = WINDOWS.swap(100, Ordering::Relaxed);
        for w in 101..=104 {
            record(w, &per);
        }
        WINDOWS.store(104, Ordering::Relaxed);
        let gain = |_| 1 << 30;
        assert_eq!(decide(start, 0, 3, gain), Verdict::Demote(3));
        // Forgotten: nothing more is said until four more windows.
        assert_eq!(decide(start, 3, 3, gain), Verdict::Keep);
        record(105, &per);
        record(106, &per);
        assert_eq!(LEVELS.lock().unwrap().get(&start).unwrap().notes.len(), 0, "windows up to 106 were made at the old views");
        record(107, &per);
        assert_eq!(LEVELS.lock().unwrap().get(&start).unwrap().notes.len(), 1);
        // A floor that gives back too little is not set, and the notes stay.
        WINDOWS.store(110, Ordering::Relaxed);
        for w in 108..=110 {
            record(w, &per);
        }
        let small = |_| MIN_GAIN - 1;
        assert_eq!(decide(start, 0, 3, small), Verdict::Keep);
        assert_eq!(LEVELS.lock().unwrap().get(&start).unwrap().notes.len(), 4);
        LEVELS.lock().unwrap().remove(&start);
        WINDOWS.store(was, Ordering::Relaxed);
    }

    #[test]
    fn the_window_is_open_only_in_its_own_frame() {
        // (The state is the process's: this test only reads the word while no window is open.)
        if STATE.load(Ordering::Relaxed) == OFF {
            assert_eq!(window_word(), 0);
        }
    }
}

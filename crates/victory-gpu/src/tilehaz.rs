//! `VICTORY_TILE_HAZARD=1` (TILEHAZ1, off by default): a diagnostic that tests, in the log, whether the tiles the
//! texture-room governor takes back from a texture (`tiles::begin_retire`, then `tiles::finish_retired`) are lost under
//! a view that still shows them, or given again under a view before the list that fills them has run.
//!
//! Why: GEOM6 found the torn faces of the opening cutscene on the 8 GB card preceded, 3.5 to 5.5 s earlier, by bursts of
//! reclaimed tiles (and the card of 24 GB never reclaims and never tore), and no log said WHICH textures lost tiles, nor
//! whether a draw could still read them. Everything here is a log line or a counter; no behaviour changes.
//!
//! What is logged and counted (all lines start with `tile hazard:`):
//! 1. every reclaim: texture (title memory start), the mips and tiles, the reason, when, and how the texture stood (on
//!    screen, silent for how long); then a second line when the tiles are really unmapped (the moment they are lost);
//! 2. "tile reclaimed under a live view": at the unmap, the host slots that show the texture and were written BEFORE the
//!    reclaim began (no remake of the views reached them: a slot a draw reads by index keeps its old first mip), and whose
//!    title view starts at or above one of the reclaimed mips, so that a shader that samples there reads an unmapped tile;
//! 3. the reverse order: a slot written to show mips whose tiles are gone ("view shown over mips reclaimed and not
//!    remapped"), and a slot written to show mips whose tiles were given again by a step whose list has not run yet
//!    ("view shown over a refill that has not run": the lists begun before that list and still in the air read the slot
//!    by index and the new view with it, the tiles hold what their last owner left);
//! 4. "unmap while submissions queued at the reclaim had not finished": the reclaims that do not wait for the lists the
//!    title made and the host had not begun (`strict` false in `begin_retire`);
//! 5. levels given again by a step whose list does not write them (zeros or the last owner's data).
//!
//! Bookkeeping is kept only for textures with a reclaim in the last `VICTORY_TILE_HAZARD_FRAMES` frames (300) and one
//! entry a host slot that shows a texture (written by `HostHeap::keep`). A draw does not name its textures: the title
//! picks them by index in the descriptor heap, so the check is at the slot, which is what the draw reads.
//!
//! Limits: a slot is judged by the time its view was written, not by what the shaders sampled; the title's first mip
//! of the view is read from the spans of the heap (`descriptor::host::placed_slots`), the mip count of the view is not
//! looked at (a view that stops before a reclaimed mip counts).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::resource::HostTexture;

/// Whether the diagnostic runs (`VICTORY_TILE_HAZARD=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TILE_HAZARD").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                frames = watch_frames(),
                log_cap = log_cap(),
                "tile hazard: VICTORY_TILE_HAZARD=1: every tile reclaim of the texture room is logged, and slots that show reclaimed mips are checked"
            );
        }
        on
    })
}

fn number(name: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |n| n.clamp(least, most))
}

/// Frames a texture stays watched after its last reclaim event (`VICTORY_TILE_HAZARD_FRAMES`).
fn watch_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_TILE_HAZARD_FRAMES", 300, 10, 100_000))
}

/// The most reclaim lines in a process (`VICTORY_TILE_HAZARD_LOG`); the warnings have their own thinning.
fn log_cap() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_TILE_HAZARD_LOG", 40_000, 100, 10_000_000))
}

const RECLAIMS: usize = 0;
const LEVELS: usize = 1;
const TILES: usize = 2;
const UNMAPS: usize = 3;
const CANCELLED: usize = 4;
const LIVE_VIEW: usize = 5;
const LIVE_SLOTS: usize = 6;
const CLEAN_UNMAPS: usize = 7;
const OVER_UNMAPPED: usize = 8;
const OVER_PENDING: usize = 9;
const PENDING_BENIGN: usize = 10;
const OPEN_HOLE: usize = 11;
const REGRANTS: usize = 12;
const REFILL_ZERO: usize = 13;
const ONSCREEN: usize = 14;
const COUNTERS: usize = 15;

/// The names of the counters, for the summary line.
const NAMES: [&str; COUNTERS] = [
    "reclaims",
    "mips",
    "tiles",
    "unmaps",
    "cancelled",
    "live_view_unmaps",
    "live_slots",
    "clean_unmaps",
    "view_over_unmapped",
    "view_over_pending_refill",
    "pending_refill_nothing_in_air",
    "unmap_before_queued_done",
    "regrants",
    "refill_not_written",
    "onscreen_reclaims",
];

static STATS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Reclaims begun so far: a slot written when this said `n` was written before reclaim `n + 1` began.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// A reclaim begun and not unmapped yet.
struct Pending {
    raw: usize,
    start: u64,
    mask: u32,
    tiles: u32,
    begun: u64,
    queued: u64,
    strict: bool,
    why: &'static str,
    ms: u64,
    frame: u64,
}

/// What is watched of a texture with a recent reclaim.
struct Entry {
    start: u64,
    tex: Weak<HostTexture>,
    /// Mips unmapped by a reclaim and not given again since.
    unmapped: u32,
    /// Mips given again, with the submission whose list fills them (`begun` when the step ran).
    pending: Vec<(u64, u32)>,
    /// Mips given by the step now running (cleared when it says what its list writes).
    newly: u32,
    last_ms: u64,
    last_frame: u64,
    unmapped_ms: u64,
}

#[derive(Default)]
struct State {
    pending: HashMap<u64, Pending>,
    entries: HashMap<usize, Entry>,
    /// (heap, slot) -> (the texture's resource, reclaims begun when it was written, when).
    slots: HashMap<(usize, u32), (usize, u64, u64)>,
    printed: [u64; COUNTERS],
    last_tick: u64,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    f(&mut state().lock().unwrap_or_else(|e| e.into_inner()))
}

fn count(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Whether the `n`th line of a kind is written: the first 200, then one in 20.
fn loud(n: u64) -> bool {
    n <= 200 || n.is_multiple_of(20)
}

/// "0,1,2,tail" for the mips of `mask` of a texture with `standard` levels that have tiles of their own.
fn mips(mask: u32, standard: u32) -> String {
    let mut out = String::new();
    let mut tail = false;
    for level in 0..32u32 {
        if mask & (1 << level) == 0 {
            continue;
        }
        if level >= standard {
            tail = true;
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&level.to_string());
    }
    if tail {
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str("tail");
    }
    out
}

fn lines_so_far() -> &'static AtomicU64 {
    static N: AtomicU64 = AtomicU64::new(0);
    &N
}

/// `begin_retire` began taking back the mips `mask` (nonzero) of `texture` (title memory at `start`), for `why`:
/// `strict` says whether the unmap waits for the lists queued by the title and not begun by the host. Returns the
/// number the unmap hands back to [`about_to_unmap`] (0: not watched).
pub(crate) fn reclaim_begun(
    start: u64,
    texture: &Arc<HostTexture>,
    mask: u32,
    why: &'static str,
    strict: bool,
) -> u64 {
    let Some(tiled) = texture.tiled.as_ref() else {
        return 0;
    };
    let raw = windows::core::Interface::as_raw(&texture.texture) as usize;
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    let (begun, finished) = crate::host::submissions();
    let queued = crate::queue::queued();
    let (ms, frame) = (crate::host::now_ms(), crate::frame::current());
    let tiles = tiled.hz_tiles(mask);
    let (onscreen, idle_ms, known, given_ago_ms) = tiled.hz_look();
    count(RECLAIMS, 1);
    count(LEVELS, u64::from(mask.count_ones()));
    count(TILES, u64::from(tiles));
    if onscreen {
        count(ONSCREEN, 1);
    }
    with(|s| {
        s.pending.insert(
            seq,
            Pending {
                raw,
                start,
                mask,
                tiles,
                begun,
                queued,
                strict,
                why,
                ms,
                frame,
            },
        );
        let e = s.entries.entry(raw).or_insert_with(|| Entry {
            start,
            tex: Arc::downgrade(texture),
            unmapped: 0,
            pending: Vec::new(),
            newly: 0,
            last_ms: ms,
            last_frame: frame,
            unmapped_ms: 0,
        });
        e.start = start;
        e.last_ms = ms;
        e.last_frame = frame;
    });
    if lines_so_far().fetch_add(1, Relaxed) < log_cap() {
        // SAFETY: a live resource.
        let desc = unsafe { texture.texture.GetDesc() };
        tracing::info!(
            texture = format_args!("{start:#x}"),
            serial = texture.serial,
            mips = %mips(mask, tiled.standard_levels()),
            tiles,
            mb = format_args!("{:.2}", f64::from(tiles) * 64.0 / 1024.0),
            why,
            width = desc.Width,
            height = desc.Height,
            mip_levels = desc.MipLevels,
            dxgi_format = desc.Format.0,
            onscreen,
            known,
            idle_ms,
            given_ago_ms,
            strict,
            submissions_begun = begun,
            submissions_finished = finished,
            queued,
            t_ms = ms,
            frame,
            seq,
            "tile hazard: reclaim begun"
        );
    }
    seq
}

/// Just before `finish_retired` unmaps the mips `eff` of `texture` (reclaim `seq`; those of the reclaim that are still on
/// their way back: an upload may have held one again): the checks of the live views and of the lists queued at the
/// reclaim.
pub(crate) fn about_to_unmap(seq: u64, texture: &Arc<HostTexture>, eff: u32) {
    let Some(tiled) = texture.tiled.as_ref() else {
        return;
    };
    let raw = windows::core::Interface::as_raw(&texture.texture) as usize;
    let Some((p, stale)) = with(|s| {
        let p = s.pending.get(&seq)?;
        let stale: Vec<u32> = s
            .slots
            .iter()
            .filter(|(_, v)| v.0 == raw && v.1 < seq)
            .map(|(k, _)| k.1)
            .collect();
        Some((
            (
                p.start, p.begun, p.queued, p.strict, p.why, p.ms, p.frame, p.mask,
            ),
            stale,
        ))
    }) else {
        return;
    };
    let (start, begun_then, queued_then, strict, why, began_ms, began_frame, _) = p;
    let standard = tiled.standard_levels();
    if eff == 0 {
        count(CANCELLED, 1);
        with(|s| s.pending.remove(&seq));
        return;
    }
    let (begun, finished) = crate::host::submissions();
    let (now, frame) = (crate::host::now_ms(), crate::frame::current());
    // The reverse order: the lists the title had queued and the host had not begun when the reclaim began.
    let owed = begun_then + queued_then;
    if !strict && owed > finished {
        count(OPEN_HOLE, 1);
        let n = STATS[OPEN_HOLE].load(Relaxed);
        if loud(n) {
            tracing::warn!(
                texture = format_args!("{start:#x}"),
                mips = %mips(eff, standard),
                why,
                waited_for = begun_then,
                queued_at_the_reclaim = queued_then,
                finished,
                begun,
                lists_not_finished = owed - finished,
                since_begin_ms = now.saturating_sub(began_ms),
                nth = n,
                "tile hazard: unmap while submissions queued at the reclaim had not finished"
            );
        }
    }
    // Live views: slots that show the texture and were written before this reclaim began.
    let top = 31 - eff.leading_zeros();
    let title: Vec<(u32, u64, u32)> = if stale.is_empty() {
        Vec::new()
    } else {
        crate::descriptor::host::placed_slots(&stale)
    };
    let live: Vec<(u32, u32)> = title
        .iter()
        .filter(|&&(_, at, first)| at == start && first <= top)
        .map(|&(slot, _, first)| (slot, first))
        .collect();
    if live.is_empty() {
        count(CLEAN_UNMAPS, 1);
    } else {
        count(LIVE_VIEW, 1);
        count(LIVE_SLOTS, live.len() as u64);
        let n = STATS[LIVE_VIEW].load(Relaxed);
        if loud(n) {
            let ages: Vec<String> = with(|s| {
                live.iter()
                    .take(4)
                    .map(|&(slot, first)| {
                        let age = s
                            .slots
                            .iter()
                            .find(|(k, v)| k.1 == slot && v.0 == raw)
                            .map_or(0, |(_, v)| now.saturating_sub(v.2));
                        format!("slot {slot} title_first {first} written {age} ms ago")
                    })
                    .collect()
            });
            let onscreen = tiled.hz_look().0;
            tracing::warn!(
                texture = format_args!("{start:#x}"),
                mips = %mips(eff, standard),
                live_slots = live.len(),
                slots_written_before = stale.len(),
                example = %ages.join("; "),
                why,
                onscreen,
                since_begin_ms = now.saturating_sub(began_ms),
                frames_since_begin = frame.saturating_sub(began_frame),
                submissions_begun = begun,
                submissions_finished = finished,
                t_ms = now,
                frame,
                nth = n,
                "tile hazard: tile reclaimed under a live view"
            );
        }
    }
}

/// After `finish_retired` unmapped the mips `mask` (the `eff` above; reclaim `seq`, `freed` bytes of tiles given back).
pub(crate) fn unmapped(seq: u64, texture: &Arc<HostTexture>, mask: u32, freed: u64) {
    let Some(tiled) = texture.tiled.as_ref() else {
        return;
    };
    let (begun, finished) = crate::host::submissions();
    let (now, frame) = (crate::host::now_ms(), crate::frame::current());
    let Some(p) = with(|s| {
        let p = s.pending.remove(&seq)?;
        if let Some(e) = s.entries.get_mut(&p.raw) {
            // What the unmap took: the levels still retiring were `mask`; what it freed is counted in bytes.
            if freed > 0 {
                e.unmapped |= p.mask & mask;
                e.unmapped_ms = now;
            }
            e.last_ms = now;
            e.last_frame = frame;
        }
        Some((p.start, p.ms, p.tiles, p.why, p.frame))
    }) else {
        return;
    };
    count(UNMAPS, 1);
    if lines_so_far().fetch_add(1, Relaxed) < log_cap() {
        tracing::info!(
            texture = format_args!("{:#x}", p.0),
            mips = %mips(mask, tiled.standard_levels()),
            tiles = p.2,
            freed_mb = format_args!("{:.2}", freed as f64 / f64::from(1 << 20)),
            why = p.3,
            since_begin_ms = now.saturating_sub(p.1),
            frames_since_begin = frame.saturating_sub(p.4),
            submissions_begun = begun,
            submissions_finished = finished,
            t_ms = now,
            frame,
            "tile hazard: reclaim unmapped"
        );
    }
}

/// `HostHeap::keep`: host slot `index` of `heap` now shows the resource `raw` (`None`: nothing of the host's).
pub(crate) fn slot_kept(heap: usize, index: u32, raw: Option<usize>) {
    let (now, frame) = (crate::host::now_ms(), crate::frame::current());
    let seq = SEQ.load(Relaxed);
    let Some(raw) = raw else {
        with(|s| s.slots.remove(&(heap, index)));
        return;
    };
    let watched = with(|s| {
        s.slots.insert((heap, index), (raw, seq, now));
        s.entries.get_mut(&raw).map(|e| {
            e.last_ms = now;
            (e.tex.clone(), e.start, e.unmapped, e.pending.clone())
        })
    });
    let Some((tex, start, unmapped, pending)) = watched else {
        return;
    };
    let Some(texture) = tex.upgrade() else {
        return;
    };
    let Some(tiled) = texture.tiled.as_ref() else {
        return;
    };
    let Some(first) = tiled.first_shown() else {
        return;
    };
    // The view shows from `first` (more if the title's own starts after it): the mips from there on.
    let shown = u32::MAX << first.min(31);
    let given = tiled.hz_given();
    let standard = tiled.standard_levels();
    let (begun, finished) = crate::host::submissions();
    let bad = shown & unmapped & !given;
    if bad != 0 {
        count(OVER_UNMAPPED, 1);
        let n = STATS[OVER_UNMAPPED].load(Relaxed);
        if loud(n) {
            tracing::warn!(
                texture = format_args!("{start:#x}"),
                slot = index,
                mips = %mips(bad, standard),
                first_shown = first,
                t_ms = now,
                frame,
                nth = n,
                "tile hazard: view shown over mips reclaimed and not remapped"
            );
        }
    }
    let waiting: u32 = pending
        .iter()
        .filter(|p| p.0 > finished)
        .fold(0, |m, p| m | p.1);
    let bad = shown & waiting;
    if bad != 0 {
        // Lists begun before the one that fills the mips and still in the air read this slot with the new view.
        let fill = pending
            .iter()
            .filter(|p| p.0 > finished && shown & p.1 != 0)
            .map(|p| p.0)
            .max()
            .unwrap_or(0);
        let earlier_in_air = fill.saturating_sub(1).saturating_sub(finished);
        if earlier_in_air == 0 {
            count(PENDING_BENIGN, 1);
        } else {
            count(OVER_PENDING, 1);
            let n = STATS[OVER_PENDING].load(Relaxed);
            if loud(n) {
                tracing::warn!(
                    texture = format_args!("{start:#x}"),
                    slot = index,
                    mips = %mips(bad, standard),
                    first_shown = first,
                    fill_submission = fill,
                    submissions_finished = finished,
                    submissions_begun = begun,
                    earlier_lists_in_air = earlier_in_air,
                    t_ms = now,
                    frame,
                    nth = n,
                    "tile hazard: view shown over a refill that has not run"
                );
            }
        }
    }
}

/// `map_taken` gave tiles to the mips `mask` of the texture `raw`, in the step of the list begun as `begun`.
pub(crate) fn mapped(raw: usize, mask: u32, standard: u32) {
    let (begun, _) = crate::host::submissions();
    let (now, frame) = (crate::host::now_ms(), crate::frame::current());
    let info = with(|s| {
        let e = s.entries.get_mut(&raw)?;
        let was = e.unmapped & mask;
        e.unmapped &= !mask;
        e.pending.push((begun, mask));
        e.newly |= mask;
        e.last_ms = now;
        e.last_frame = frame;
        Some((e.start, was, now.saturating_sub(e.unmapped_ms)))
    });
    let Some((start, was, since)) = info else {
        return;
    };
    if was != 0 {
        count(REGRANTS, u64::from(was.count_ones()));
        if lines_so_far().fetch_add(1, Relaxed) < log_cap() {
            tracing::info!(
                texture = format_args!("{start:#x}"),
                mips = %mips(was, standard),
                since_unmap_ms = since,
                fill_submission = begun,
                t_ms = now,
                frame,
                "tile hazard: reclaimed mips given tiles again"
            );
        }
    }
}

/// The step that gave tiles says which mips its list writes (`written`; `u32::MAX` for the card's own writes): the ones
/// it gave and does not write are filled with zeros or with what the tiles' last owner left.
pub(crate) fn refill_written(raw: usize, written: u32, standard: u32) {
    let (now, frame) = (crate::host::now_ms(), crate::frame::current());
    let info = with(|s| {
        let e = s.entries.get_mut(&raw)?;
        let newly = std::mem::take(&mut e.newly);
        // (The levels the card packs together are written together: all of them when any is.)
        let tail = u32::MAX << standard.min(31);
        let written = if written & tail != 0 {
            written | tail
        } else {
            written
        };
        Some((e.start, newly & !written))
    });
    let Some((start, bad)) = info else {
        return;
    };
    if bad != 0 {
        count(REFILL_ZERO, u64::from(bad.count_ones()));
        let n = STATS[REFILL_ZERO].load(Relaxed);
        if loud(n) {
            tracing::warn!(
                texture = format_args!("{start:#x}"),
                mips = %mips(bad, standard),
                t_ms = now,
                frame,
                nth = n,
                "tile hazard: mips given tiles by a step whose list does not write them (zeros or the last owner's data)"
            );
        }
    }
}

/// Once a pass: forgets textures not watched any more, and writes a line once a second when something happened.
pub(crate) fn tick() {
    let now = crate::host::now_ms();
    let frame = crate::frame::current();
    let line = with(|s| {
        if now < s.last_tick + 1000 {
            return None;
        }
        s.last_tick = now;
        let gone = |e: &Entry| {
            e.tex.strong_count() == 0
                || (frame.saturating_sub(e.last_frame) >= watch_frames()
                    && now.saturating_sub(e.last_ms) >= 3000)
        };
        s.entries.retain(|_, e| !gone(e));
        s.pending.retain(|_, p| now.saturating_sub(p.ms) < 120_000);
        let mut text = String::new();
        let mut any = false;
        for (i, name) in NAMES.iter().enumerate() {
            let v = STATS[i].load(Relaxed);
            let d = v - s.printed[i];
            s.printed[i] = v;
            if d > 0 {
                any = true;
            }
            if !text.is_empty() {
                text.push_str(", ");
            }
            text.push_str(&format!("{name} {d} ({v})"));
        }
        any.then(|| {
            format!(
                "{text}; watched textures {}, slots shown {}, reclaims waiting for their unmap {}",
                s.entries.len(),
                s.slots.len(),
                s.pending.len()
            )
        })
    });
    if let Some(line) = line {
        tracing::info!(
            t_ms = now,
            frame,
            "tile hazard: last second (total in brackets): {line}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mips_are_listed_with_the_tail_last() {
        assert_eq!(mips(0b0111, 4), "0,1,2");
        assert_eq!(mips(0b1_1100, 3), "2,tail");
        assert_eq!(mips(0, 3), "");
        assert_eq!(mips(0b1000, 3), "tail");
    }

    #[test]
    fn the_first_two_hundred_lines_are_written_then_one_in_twenty() {
        assert!(loud(1) && loud(200));
        assert!(!loud(201));
        assert!(loud(220));
    }
}

//! FLATTEX1: two instruments for the textures that stay wrong for the whole process (the flat yellow face and the black
//! diner ceiling of the opening cutscene), both off by default.
//!
//! The counters of the mosaic4 looks are per process and the defective texture is silent in them: a texture that is
//! never found filled leaves no line. So:
//!
//! - `VICTORY_FLAT_DETECT=1`: every upload whose source read blank (zeros, or one repeated word: a flat colour) is kept
//!   in a table (slot, memory, kind, the moment, whether BLANK_DEFER put it off and uploaded it as it was, what the write
//!   watch did). A slow sweep (a few slots every pass, each slot at most every [`EVERY_MS`]) reads the memory again. A
//!   texture older than [`MIN_AGE_MS`] that still reads blank is logged once when it is on screen (the tiles' own note) or
//!   of face size, with its description (format, size, levels, tiling), the follow it still has (looks made, or ended)
//!   and the watch; one that now reads as a picture but was never uploaded again is logged once as "filled and not
//!   found". A census line says the totals. The lines are rate limited ([`Gate`]).
//! - `VICTORY_RELOOK_AT_S=<s>`: at that second after the start (the clock of the shots' "+N") every placed texture slot is
//!   made due once, as if the title had written it, so the pass compares the whole memory with what the host copy holds and
//!   uploads what differs. Counters (and the first lines) say how many slots were made due, were the same, were found
//!   changed and were uploaded again. If the face and the ceiling heal in the shots after it, they were fills nothing looked
//!   at; if not, the memory itself is still blank, or the levels have no tiles.
//!
//! - `VICTORY_RELOOK_ROLL=<s>` (TEXDEBT1): the forced look made rolling. A rotating batch of the placed slots is made due
//!   each pass so that every slot is compared with the memory once every `<s>` seconds, the pass's own time and byte budget
//!   spreading the work over frames. A slot found changed is uploaded by the ordinary pass; one found the same has its
//!   follow (the looks and the write watch) started again. Counters say what the roll compared, found changed (and of
//!   those, which were on screen and which path had them: armed or not, still followed or ended), uploaded, and what it
//!   cost in the pass.
//!
//! Nothing here changes what is uploaded except the forced look of the second switch and the roll of the third.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock, Weak};

/// The least age (ms since the upload) of a texture the sweep judges: before it the follow is still on its first looks.
pub(crate) const MIN_AGE_MS: u64 = 15_000;
/// How often a slot is read again by the sweep (ms), and how many slots a pass reads at most.
pub(crate) const EVERY_MS: u64 = 5_000;
pub(crate) const PER_PASS: usize = 24;
/// A texture of at least this many bytes is of face size (a 1024x1024 BC1 is 700,416): it is logged when it still reads
/// blank although nothing says it is on screen.
pub(crate) const FACE_BYTES: u64 = 512 << 10;
/// A texture on screen (a tiled one that a table read or a note named within this many ms) of at least this many bytes
/// is logged; the ceiling's tiles are smaller than the faces.
pub(crate) const SCREEN_BYTES: u64 = 128 << 10;
pub(crate) const SCREEN_MS: u64 = 12_000;

/// What a memory reads as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// All zeros.
    Zero,
    /// One repeated word (a flat colour of the block formats).
    Flat,
    /// Anything else.
    Picture,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Source::Zero => "zero",
            Source::Flat => "flat word",
            Source::Picture => "picture",
        }
    }

    pub(crate) fn blank(self) -> bool {
        self != Source::Picture
    }
}

/// `VICTORY_FLAT_DETECT=1`.
pub(crate) fn detect_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FLAT_DETECT").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_RELOOK_AT_S=<s>` (seconds, may have a fraction; 0 or anything else: off) as milliseconds on the clock of
/// `crate::host::now_ms`.
pub(crate) fn relook_at_ms() -> Option<u64> {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    *AT.get_or_init(|| parse_relook(std::env::var("VICTORY_RELOOK_AT_S").ok().as_deref()))
}

pub(crate) fn parse_relook(text: Option<&str>) -> Option<u64> {
    let seconds = text?.trim().parse::<f64>().ok()?;
    (seconds.is_finite() && seconds > 0.0 && seconds < 86_400.0).then(|| (seconds * 1000.0) as u64)
}

/// A texture's description, from its upload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Info {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub first: u32,
    pub held: u32,
    pub mapped: u64,
    pub tiled: bool,
    pub bytes: u64,
}

static INFO: LazyLock<Mutex<HashMap<u64, Info>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// The description of the texture whose memory starts at `at`, as its last upload saw it (`VICTORY_FLAT_DETECT`).
pub(crate) fn describe(at: u64, info: Info) {
    INFO.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(at, info);
}

fn info_of(at: u64) -> Option<Info> {
    INFO.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&at)
        .copied()
}

/// A line limiter: at most `per_window` in a window of `window_ms`, and `total` in all.
#[derive(Debug)]
pub(crate) struct Gate {
    per_window: u32,
    window_ms: u64,
    total: u32,
    start: u64,
    used: u32,
    said: u32,
    dropped: u64,
}

impl Gate {
    pub(crate) const fn new(per_window: u32, window_ms: u64, total: u32) -> Gate {
        Gate {
            per_window,
            window_ms,
            total,
            start: 0,
            used: 0,
            said: 0,
            dropped: 0,
        }
    }

    pub(crate) fn allow(&mut self, now: u64) -> bool {
        if now >= self.start + self.window_ms || self.start == 0 {
            self.start = now.max(1);
            self.used = 0;
        }
        if self.used >= self.per_window || self.said >= self.total {
            self.dropped += 1;
            return false;
        }
        self.used += 1;
        self.said += 1;
        true
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// One tracked upload of a blank source.
#[derive(Clone, Debug)]
pub(crate) struct Track {
    pub at: u64,
    pub len: u64,
    /// What the source read at the upload (`Zero` or `Flat`).
    pub kind: Source,
    /// The moment of the upload (`crate::mosaic4::clock`).
    pub uploaded_ms: u64,
    /// BLANK_DEFER put the first upload off and then uploaded it as it was.
    pub as_is: bool,
    /// What the write watch did at the upload: `A` armed, `L` left for a later pass (the caps), `N` not watchable, `W`
    /// armed before, `-` not asked.
    pub watch: char,
    /// What the sweep last read, and when (0: never).
    pub state: Option<Source>,
    pub scanned_ms: u64,
    /// Lines said: bit 0 still blank, bit 1 filled and not found.
    pub said: u8,
    pub texture: Option<Weak<crate::resource::HostTexture>>,
}

/// What a sweep read says of a track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Still blank or flat.
    Still,
    /// Reads as a picture now, and was not uploaded again: nobody found the fill.
    Missed,
    Quiet,
}

/// What an upload did to the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Upload {
    Tracked,
    /// The same memory, still blank: the first moment is kept.
    Same,
    /// A picture was uploaded for a slot that was tracked as blank: found.
    Found,
    Nothing,
}

#[derive(Default)]
pub(crate) struct Registry {
    tracks: BTreeMap<u32, Track>,
    as_is: HashSet<u32>,
    cursor: u32,
}

/// The totals the census line says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub tracked: u64,
    pub zero: u64,
    pub flat: u64,
    pub as_is: u64,
    pub armed: u64,
    pub judged: u64,
    pub still_old: u64,
    pub still_big: u64,
    pub unfound: u64,
}

impl Registry {
    /// BLANK_DEFER's wait of `slot` ended: uploaded as it was (`as_is`), or filled (not).
    pub(crate) fn put_off_ended(&mut self, slot: u32, as_is: bool) {
        if as_is {
            self.as_is.insert(slot);
        } else {
            self.as_is.remove(&slot);
        }
    }

    /// Slot `slot` was uploaded from memory `[at, at + len)`; `blank` is what the source read (`Picture`: not blank).
    pub(crate) fn uploaded(
        &mut self,
        slot: u32,
        (at, len): (u64, u64),
        blank: Source,
        watch: char,
        now: u64,
        texture: Option<Weak<crate::resource::HostTexture>>,
    ) -> Upload {
        if !blank.blank() {
            self.as_is.remove(&slot);
            return if self.tracks.remove(&slot).is_some() {
                Upload::Found
            } else {
                Upload::Nothing
            };
        }
        if let Some(old) = self.tracks.get_mut(&slot)
            && old.at == at
            && old.len == len
        {
            if watch != '-' && watch != 'W' {
                old.watch = watch;
            }
            if texture.is_some() {
                old.texture = texture;
            }
            return Upload::Same;
        }
        let as_is = self.as_is.remove(&slot);
        self.tracks.insert(
            slot,
            Track {
                at,
                len,
                kind: blank,
                uploaded_ms: now,
                as_is,
                watch,
                state: None,
                scanned_ms: 0,
                said: 0,
                texture,
            },
        );
        Upload::Tracked
    }

    /// A look armed the slot (or did not) after its upload.
    pub(crate) fn armed_by_look(&mut self, slot: u32, watch: char) {
        if let Some(track) = self.tracks.get_mut(&slot) {
            track.watch = watch;
        }
    }

    /// The slot's texture went (the title made it another one): not tracked any more.
    pub(crate) fn forget(&mut self, slot: u32) {
        self.tracks.remove(&slot);
        self.as_is.remove(&slot);
    }

    /// Up to `most` slots, from the cursor on and round, that are at least `min_age` old and were last read at least
    /// `every` ms ago: (slot, memory, length).
    pub(crate) fn pick(
        &mut self,
        now: u64,
        most: usize,
        min_age: u64,
        every: u64,
    ) -> Vec<(u32, u64, u64)> {
        let mut picked = Vec::new();
        let cursor = self.cursor;
        for (&slot, track) in self
            .tracks
            .range(cursor..)
            .chain(self.tracks.range(..cursor))
        {
            if picked.len() >= most {
                break;
            }
            if now.saturating_sub(track.uploaded_ms) >= min_age
                && (track.scanned_ms == 0 || now.saturating_sub(track.scanned_ms) >= every)
            {
                picked.push((slot, track.at, track.len));
            }
        }
        if let Some(&(last, ..)) = picked.last() {
            self.cursor = last.wrapping_add(1);
        }
        picked
    }

    /// The sweep read slot `slot`'s memory: `None` when it is not mapped (nothing judged).
    pub(crate) fn judged(
        &mut self,
        slot: u32,
        read: Option<Source>,
        now: u64,
    ) -> (Verdict, Option<Track>) {
        let Some(track) = self.tracks.get_mut(&slot) else {
            return (Verdict::Quiet, None);
        };
        track.scanned_ms = now.max(1);
        track.state = read;
        let verdict = match read {
            None => Verdict::Quiet,
            Some(Source::Picture) => Verdict::Missed,
            Some(_) => Verdict::Still,
        };
        (verdict, Some(track.clone()))
    }

    /// A line was said about the slot (bit 0 or 1).
    pub(crate) fn said(&mut self, slot: u32, bit: u8) {
        if let Some(track) = self.tracks.get_mut(&slot) {
            track.said |= bit;
        }
    }

    pub(crate) fn census(&self, now: u64) -> Census {
        let mut c = Census::default();
        for track in self.tracks.values() {
            c.tracked += 1;
            match track.kind {
                Source::Zero => c.zero += 1,
                Source::Flat => c.flat += 1,
                Source::Picture => {}
            }
            c.as_is += u64::from(track.as_is);
            c.armed += u64::from(track.watch == 'A');
            if track.state.is_some() {
                c.judged += 1;
            }
            let old = now.saturating_sub(track.uploaded_ms) >= MIN_AGE_MS;
            match track.state {
                Some(Source::Zero | Source::Flat) if old => {
                    c.still_old += 1;
                    c.still_big += u64::from(track.len >= FACE_BYTES);
                }
                Some(Source::Picture) => c.unfound += 1,
                _ => {}
            }
        }
        c
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.tracks.len()
    }
}

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(|| Mutex::new(Registry::default()));

fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the start: uploads of a blank source tracked, tracked uploads ended by a later upload of a picture, slots read by
/// the sweep, reads that found a slot still blank (not yet said), slots found filled and not found (once a slot), lines
/// dropped by the gates.
pub(crate) static COUNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What a memory reads as now: the three windows of `crate::texture::fingerprint_scan` (the start, the middle and the end).
fn classify(at: u64, len: u64) -> Source {
    let (_, _, blank) = crate::texture::fingerprint_scan(at, len, true);
    if !blank {
        Source::Picture
    } else if crate::texture::zero_source(at, len) {
        Source::Zero
    } else {
        Source::Flat
    }
}

/// BLANK_DEFER's decision about a first upload of `slot` (`wait`: put off now; `as_is`: its wait ended, uploaded as it is).
pub(crate) fn put_off_ended(slot: u32, as_is: bool) {
    registry().put_off_ended(slot, as_is);
}

/// An upload of `slot` from `[at, at + len)` whose source read `blank` (`blank` false: a picture or noise); `watch` as
/// [`Track::watch`]. `resource` is the title's texture object, for the host copy's tiles.
pub(crate) fn uploaded(
    slot: u32,
    at: u64,
    len: u64,
    blank: bool,
    watch: char,
    resource: crate::object::This,
) {
    let kind = if !blank {
        Source::Picture
    } else if crate::texture::zero_source(at, len) {
        Source::Zero
    } else {
        Source::Flat
    };
    let texture = if blank && !resource.is_null() {
        crate::resource::made_copy(resource).map(|made| std::sync::Arc::downgrade(&made))
    } else {
        None
    };
    let now = crate::mosaic4::clock();
    match registry().uploaded(slot, (at, len), kind, watch, now, texture) {
        Upload::Tracked => {
            COUNT[0].fetch_add(1, Relaxed);
        }
        Upload::Found => {
            COUNT[1].fetch_add(1, Relaxed);
        }
        Upload::Same | Upload::Nothing => {}
    }
}

/// A look armed (or did not) the write watch of a tracked slot.
pub(crate) fn armed_by_look(slot: u32, watch: char) {
    registry().armed_by_look(slot, watch);
}

/// What `texwatch::Arm` says, as the letter of [`Track::watch`].
pub(crate) fn watch_letter(arm: crate::texwatch::Arm) -> char {
    match arm {
        crate::texwatch::Arm::Armed => 'A',
        crate::texwatch::Arm::Later => 'L',
        crate::texwatch::Arm::Not => 'N',
        crate::texwatch::Arm::Already => 'W',
    }
}

static SCREEN_GATE: Mutex<Gate> = Mutex::new(Gate::new(20, 5_000, 300));
static FACE_GATE: Mutex<Gate> = Mutex::new(Gate::new(6, 5_000, 150));
static MISSED_GATE: Mutex<Gate> = Mutex::new(Gate::new(10, 5_000, 200));
static RELOOK_GATE: Mutex<Gate> = Mutex::new(Gate::new(20, 5_000, 300));

fn gate(g: &'static Mutex<Gate>, now: u64) -> bool {
    let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
    let ok = g.allow(now);
    if !ok {
        COUNT[5].fetch_add(1, Relaxed);
    }
    ok
}

/// What the host copy of a texture says: on screen, the bytes of tiles, the first level shown.
struct HostCopy {
    onscreen: Option<bool>,
    given: Option<u64>,
    first_shown: Option<Option<u32>>,
}

fn copy_of(track: &Track) -> HostCopy {
    let made = track.texture.as_ref().and_then(Weak::upgrade);
    match made.as_ref().and_then(|m| m.tiled.as_ref()) {
        Some(tiled) => HostCopy {
            onscreen: Some(tiled.onscreen(SCREEN_MS)),
            given: Some(tiled.given_bytes()),
            first_shown: Some(tiled.first_shown()),
        },
        None => HostCopy {
            onscreen: None,
            given: None,
            first_shown: None,
        },
    }
}

fn yes(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown (not tiled, or its host copy is gone)",
    }
}

fn describe_line(
    track: &Track,
    now: u64,
    follow: Option<u8>,
    copy: &HostCopy,
    slot: u32,
    what: &'static str,
    now_reads: Source,
) {
    let info = info_of(track.at).unwrap_or_default();
    let follow = follow.map_or_else(|| "ended".to_string(), |looks| format!("on, {looks} looks"));
    let shown = match copy.first_shown {
        Some(Some(level)) => level.to_string(),
        Some(None) => "none".to_string(),
        None => "n/a".to_string(),
    };
    tracing::warn!(
        slot,
        address = format_args!("{:#x}", track.at),
        bytes = track.len,
        format = info.format,
        width = info.width,
        height = info.height,
        levels = info.levels,
        first_level = info.first,
        held = format_args!("{:#x}", info.held),
        mapped = info.mapped,
        tiled = info.tiled,
        reads_now = now_reads.name(),
        read_at_upload = track.kind.name(),
        upload_age_ms = now.saturating_sub(track.uploaded_ms),
        put_off_then_uploaded_as_it_was = track.as_is,
        watch_at_upload = %track.watch,
        watch_armed_now = crate::texwatch::armed(slot),
        follow = %follow,
        on_screen = yes(copy.onscreen),
        tile_bytes_given = copy.given.map_or(-1, |g| g as i64),
        first_level_shown = %shown,
        "flat: {what}"
    );
}

/// A pass of the sweep (diagnostics: `VICTORY_FLAT_DETECT=1`).
fn sweep(host: &crate::descriptor::host::HostHeap, now: u64) {
    let clock = crate::mosaic4::clock();
    let picked = registry().pick(clock, PER_PASS, MIN_AGE_MS, EVERY_MS);
    for (slot, at, len) in picked {
        let mapped = len > 0 && crate::texture::mapped_bytes(at as *const u8, len as usize) >= len;
        let read = if mapped {
            Some(classify(at, len))
        } else {
            None
        };
        COUNT[2].fetch_add(1, Relaxed);
        let (verdict, track) = registry().judged(slot, read, clock);
        let (Some(track), Some(read)) = (track, read) else {
            continue;
        };
        let follow = host
            .texture_slot_checked(slot)
            .map(|(_, _, _, looks, _, _)| looks);
        match verdict {
            Verdict::Still => {
                COUNT[3].fetch_add(u64::from(track.said & 1 == 0), Relaxed);
                if track.said & 1 != 0 {
                    continue;
                }
                let copy = copy_of(&track);
                let on_screen = copy.onscreen == Some(true) && track.len >= SCREEN_BYTES;
                let face = track.len >= FACE_BYTES;
                let ok = if on_screen {
                    gate(&SCREEN_GATE, now)
                } else if face {
                    gate(&FACE_GATE, now)
                } else {
                    false
                };
                if ok {
                    describe_line(
                        &track,
                        clock,
                        follow,
                        &copy,
                        slot,
                        "a texture whose source was blank at its upload still reads blank",
                        read,
                    );
                    registry().said(slot, 1);
                }
            }
            Verdict::Missed => {
                if track.said & 2 != 0 {
                    continue;
                }
                COUNT[4].fetch_add(1, Relaxed);
                registry().said(slot, 2);
                if gate(&MISSED_GATE, now) {
                    let copy = copy_of(&track);
                    describe_line(
                        &track,
                        clock,
                        follow,
                        &copy,
                        slot,
                        "a texture uploaded from a blank source now reads as a picture and nothing uploaded it again: the fill was not found",
                        read,
                    );
                }
            }
            Verdict::Quiet => {}
        }
    }
}

// ---- the forced look ----

/// Set once the forced look has been made.
static RELOOK_DONE: AtomicBool = AtomicBool::new(false);
/// Set while slots of the forced look may be waiting in the pass.
static RELOOK_ACTIVE: AtomicBool = AtomicBool::new(false);
/// The slots made due by the forced look that the pass has not finished: with whether it found them changed.
static RELOOK_SET: LazyLock<Mutex<HashMap<u32, bool>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
/// Slots made due; found the same; found changed; uploaded again; left to their draws (tabled).
pub(crate) static RELOOK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static RELOOK_STARTED: AtomicU64 = AtomicU64::new(0);

/// What the pass did with a slot of the forced look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Same,
    Changed,
    Uploaded,
    Tabled,
}

/// Whether the forced look or the roll has slots that may be waiting in the pass.
pub(crate) fn looking() -> bool {
    RELOOK_ACTIVE.load(Relaxed) || ROLL_ACTIVE.load(Relaxed)
}

/// The pass looked at `index` and `outcome`: counted if the forced look made it due.
pub(crate) fn relooked(index: u32, outcome: Outcome) {
    if RELOOK_ACTIVE.load(Relaxed) {
        let mut set = RELOOK_SET.lock().unwrap_or_else(|e| e.into_inner());
        count_outcome(&mut set, index, outcome);
    }
    if ROLL_ACTIVE.load(Relaxed) {
        let mut roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
        roll.outcome(index, outcome);
    }
}

pub(crate) fn count_outcome(set: &mut HashMap<u32, bool>, index: u32, outcome: Outcome) -> bool {
    count_outcome_in(set, &RELOOK, index, outcome)
}

/// [`count_outcome`] into `counters` (slots made due is index 0 and is not counted here: same, changed, uploaded, tabled).
pub(crate) fn count_outcome_in(
    set: &mut HashMap<u32, bool>,
    counters: &[AtomicU64; 5],
    index: u32,
    outcome: Outcome,
) -> bool {
    let Some(changed) = set.get_mut(&index) else {
        return false;
    };
    match outcome {
        Outcome::Same => {
            set.remove(&index);
            counters[1].fetch_add(1, Relaxed);
        }
        Outcome::Changed => {
            if !*changed {
                *changed = true;
                counters[2].fetch_add(1, Relaxed);
            }
        }
        Outcome::Uploaded => {
            let was = *changed;
            set.remove(&index);
            if !was {
                counters[2].fetch_add(1, Relaxed);
            }
            counters[3].fetch_add(1, Relaxed);
        }
        Outcome::Tabled => {
            set.remove(&index);
            counters[4].fetch_add(1, Relaxed);
        }
    }
    true
}

/// The pass found slot `index`, made due by the forced look, changed: a line about the texture (`memory`: where it is).
pub(crate) fn relook_found(index: u32, memory: Option<(u64, u64)>, on_screen: bool) {
    if ROLL_ACTIVE.load(Relaxed) {
        roll_found(index, memory, on_screen);
    }
    if !RELOOK_ACTIVE.load(Relaxed) {
        return;
    }
    let first = {
        let set = RELOOK_SET.lock().unwrap_or_else(|e| e.into_inner());
        set.get(&index).is_some_and(|&changed| !changed)
    };
    relooked(index, Outcome::Changed);
    if !first {
        return;
    }
    let now = crate::host::now_ms();
    if !gate(&RELOOK_GATE, now) {
        return;
    }
    let (at, len) = memory.unwrap_or((0, 0));
    let info = info_of(at).unwrap_or_default();
    let track = registry().tracks.get(&index).cloned();
    tracing::warn!(
        slot = index,
        address = format_args!("{at:#x}"),
        bytes = len,
        format = info.format,
        width = info.width,
        height = info.height,
        levels = info.levels,
        tiled = info.tiled,
        tracked_blank_at_upload = track.is_some(),
        read_at_upload = %track.as_ref().map_or("not tracked", |t| t.kind.name()),
        upload_age_ms = track.as_ref().map_or(0, |t| crate::mosaic4::clock().saturating_sub(t.uploaded_ms)),
        put_off_then_uploaded_as_it_was = track.as_ref().is_some_and(|t| t.as_is),
        watch_at_upload = %track.as_ref().map_or('-', |t| t.watch),
        "flat: VICTORY_RELOOK_AT_S: the memory of this texture differs from what was uploaded (a fill nothing found)"
    );
}

// ---- VICTORY_RELOOK_ROLL (TEXDEBT1) ----

/// `VICTORY_RELOOK_ROLL=<s>`: seconds for the roll to compare every placed slot once (may have a fraction; 0 or text: off).
pub(crate) fn roll_cycle_ms() -> Option<u64> {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    *AT.get_or_init(|| parse_relook(std::env::var("VICTORY_RELOOK_ROLL").ok().as_deref()))
}

/// The roll never makes more than this many slots due in one pass, and makes none while this many are waiting for the
/// pass (a slow frame, or a card with no room, must not pile the compares up).
pub(crate) const ROLL_MAX_PER_PASS: usize = 512;
pub(crate) const ROLL_MAX_WAITING: usize = 2048;
/// The least gap between two batches (ms).
pub(crate) const ROLL_GAP_MS: u64 = 50;

static ROLL_ACTIVE: AtomicBool = AtomicBool::new(false);
static ROLL: LazyLock<Mutex<Roll>> = LazyLock::new(|| Mutex::new(Roll::default()));
static ROLL_GATE: Mutex<Gate> = Mutex::new(Gate::new(5, 10_000, 100));

/// Counters of the roll: made due, same, found changed, uploaded again, left to the draws (tabled).
pub(crate) static ROLL_COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// 0 changed on screen (the room's note); 1..=4 changed by the path that should have had them: write watch armed and the
/// follow still on / armed and the follow ended / not armed and the follow on / not armed and the follow ended;
/// 5 cycles completed; 6 batches made; 7 batches skipped for a backlog; 8 ns spent in the pass on rolled slots.
pub(crate) static ROLL_MORE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// What the roll keeps between passes.
#[derive(Default)]
pub(crate) struct Roll {
    /// The placed slots of this cycle (a snapshot taken when it began) and the next one to take.
    slots: Vec<u32>,
    cursor: usize,
    /// The moment of the last batch (0: none yet) and the fraction of a slot owed.
    last_ms: u64,
    owed: f64,
    /// Slots made due that the pass has not finished: whether it found them changed, and the class of the path.
    set: HashMap<u32, bool>,
    class: HashMap<u32, u8>,
}

/// How many slots are due at `now` for a cycle of `cycle_ms` over `total` slots since `last` (a fraction carried in
/// `owed`), at most `ROLL_MAX_PER_PASS`: the batch size and the fraction left.
pub(crate) fn roll_batch(total: usize, cycle_ms: u64, elapsed_ms: u64, owed: f64) -> (usize, f64) {
    if total == 0 || cycle_ms == 0 {
        return (0, 0.0);
    }
    let due = owed + total as f64 * elapsed_ms as f64 / cycle_ms as f64;
    let take = (due.floor() as usize).min(ROLL_MAX_PER_PASS);
    // What the cap left over is dropped, not carried: a long stall does not become a burst afterwards.
    (
        take,
        if take == ROLL_MAX_PER_PASS {
            0.0
        } else {
            due - take as f64
        },
    )
}

/// The next `take` of `len` slots from `cursor`: the range, the cursor after it and whether the cycle ended.
pub(crate) fn roll_next(
    cursor: usize,
    len: usize,
    take: usize,
) -> (std::ops::Range<usize>, usize, bool) {
    let from = cursor.min(len);
    let to = (from + take).min(len);
    (from..to, if to >= len { 0 } else { to }, to >= len)
}

impl Roll {
    fn outcome(&mut self, index: u32, outcome: Outcome) {
        let before = self.set.get(&index).copied();
        if !count_outcome_in(&mut self.set, &ROLL_COUNT, index, outcome) {
            return;
        }
        // The class of a slot is counted once, when it is first found changed.
        if matches!(outcome, Outcome::Changed | Outcome::Uploaded) && before == Some(false) {
            if let Some(&c) = self.class.get(&index) {
                ROLL_MORE[1 + usize::from(c.min(3))].fetch_add(1, Relaxed);
            }
        }
        if !self.set.contains_key(&index) {
            self.class.remove(&index);
        }
    }
}

/// One pass of the roll: makes the next batch of placed slots due (`texture_slots_roll`).
pub(crate) fn roll_tick(
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    now: u64,
    cycle_ms: u64,
) {
    let mut roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
    if roll.last_ms == 0 {
        roll.last_ms = now.max(1);
        ROLL_ACTIVE.store(true, Relaxed);
        return;
    }
    let elapsed = now.saturating_sub(roll.last_ms);
    if elapsed >= ROLL_GAP_MS {
        if roll.set.len() > ROLL_MAX_WAITING {
            ROLL_MORE[7].fetch_add(1, Relaxed);
            roll.last_ms = now;
            roll.owed = 0.0;
        } else {
            if roll.slots.is_empty() {
                roll.slots = host.texture_slots_placed();
                roll.cursor = 0;
            }
            let (take, owed) = roll_batch(roll.slots.len(), cycle_ms, elapsed, roll.owed);
            roll.owed = owed;
            roll.last_ms = now;
            if take > 0 {
                let (range, cursor, ended) = roll_next(roll.cursor, roll.slots.len(), take);
                roll.cursor = cursor;
                let batch: Vec<u32> = roll.slots[range].to_vec();
                if ended {
                    roll.slots = Vec::new();
                    ROLL_MORE[5].fetch_add(1, Relaxed);
                }
                let made = host.texture_slots_roll(&batch, frame);
                ROLL_MORE[6].fetch_add(1, Relaxed);
                ROLL_COUNT[0].fetch_add(made.len() as u64, Relaxed);
                for (slot, class) in made {
                    roll.set.insert(slot, false);
                    roll.class.insert(slot, class);
                }
            }
        }
    }
    drop(roll);
    static LAST_LINE: AtomicU64 = AtomicU64::new(0);
    if now >= LAST_LINE.load(Relaxed) + 10_000 {
        let first = LAST_LINE.swap(now, Relaxed) == 0;
        if !first {
            let waiting = ROLL.lock().unwrap_or_else(|e| e.into_inner()).set.len();
            let ns = ROLL_MORE[8].load(Relaxed);
            tracing::info!(
                cycle_s = cycle_ms / 1000,
                compared = ROLL_COUNT[0].load(Relaxed),
                same = ROLL_COUNT[1].load(Relaxed),
                found_changed = ROLL_COUNT[2].load(Relaxed),
                uploaded_again = ROLL_COUNT[3].load(Relaxed),
                left_to_draws_tabled = ROLL_COUNT[4].load(Relaxed),
                changed_on_screen = ROLL_MORE[0].load(Relaxed),
                changed_armed_followed = ROLL_MORE[1].load(Relaxed),
                changed_armed_follow_ended = ROLL_MORE[2].load(Relaxed),
                changed_unarmed_followed = ROLL_MORE[3].load(Relaxed),
                changed_unarmed_follow_ended = ROLL_MORE[4].load(Relaxed),
                cycles = ROLL_MORE[5].load(Relaxed),
                batches = ROLL_MORE[6].load(Relaxed),
                batches_skipped_for_backlog = ROLL_MORE[7].load(Relaxed),
                still_waiting = waiting,
                ms_in_pass_total = ns / 1_000_000,
                ms_in_pass_per_process_s = ns as f64 / 1e6 / (now.max(1) as f64 / 1e3),
                frame,
                "flat: VICTORY_RELOOK_ROLL counters"
            );
        }
    }
}

/// The pass found a slot of the roll changed: counted (on screen by the room's note), a few lines about the textures.
fn roll_found(index: u32, memory: Option<(u64, u64)>, on_screen: bool) {
    let first = {
        let mut roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
        let first = roll.set.get(&index).is_some_and(|&changed| !changed);
        roll.outcome(index, Outcome::Changed);
        first
    };
    if !first {
        return;
    }
    if on_screen {
        ROLL_MORE[0].fetch_add(1, Relaxed);
    }
    let now = crate::host::now_ms();
    if !gate(&ROLL_GATE, now) {
        return;
    }
    let (at, len) = memory.unwrap_or((0, 0));
    let info = info_of(at).unwrap_or_default();
    tracing::info!(
        slot = index,
        address = format_args!("{at:#x}"),
        bytes = len,
        format = info.format,
        width = info.width,
        height = info.height,
        levels = info.levels,
        tiled = info.tiled,
        on_screen,
        "flat: VICTORY_RELOOK_ROLL: the memory of this texture differs from what was uploaded (found by the roll)"
    );
}

/// Times the pass's work on a slot of the roll: dropped at the end of its turn, adds the time to the counter.
pub(crate) struct RollTimer(std::time::Instant);

impl Drop for RollTimer {
    fn drop(&mut self) {
        ROLL_MORE[8].fetch_add(self.0.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A timer for slot `index` if the roll made it due and has not seen it finished (None: no cost beyond the flag).
pub(crate) fn roll_timer(index: u32) -> Option<RollTimer> {
    if !ROLL_ACTIVE.load(Relaxed) {
        return None;
    }
    let roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
    roll.set
        .contains_key(&index)
        .then(|| RollTimer(std::time::Instant::now()))
}

/// Every pass that has nothing better: the forced look at its second, the roll, the sweep, and the census lines.
pub(crate) fn tick(host: &crate::descriptor::host::HostHeap, frame: u64) {
    let detect = detect_on();
    let relook = relook_at_ms();
    let roll = roll_cycle_ms();
    if !detect && relook.is_none() && roll.is_none() {
        return;
    }
    let now = crate::host::now_ms();
    if let Some(cycle) = roll {
        roll_tick(host, frame, now, cycle);
    }
    if let Some(at) = relook
        && now >= at
        && !RELOOK_DONE.swap(true, Relaxed)
    {
        let slots = host.texture_slots_relook(frame);
        RELOOK[0].store(slots.len() as u64, Relaxed);
        RELOOK_STARTED.store(now.max(1), Relaxed);
        *RELOOK_SET.lock().unwrap_or_else(|e| e.into_inner()) =
            slots.iter().map(|&s| (s, false)).collect();
        RELOOK_ACTIVE.store(true, Relaxed);
        tracing::warn!(
            slots = slots.len(),
            at_ms = now,
            frame,
            "flat: VICTORY_RELOOK_AT_S: every placed texture slot is made due for a full look at the memory"
        );
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LAST_RELOOK: AtomicU64 = AtomicU64::new(0);
    static LAST_SWEEP: AtomicU64 = AtomicU64::new(0);
    if detect && now >= LAST_SWEEP.load(Relaxed) + 100 {
        LAST_SWEEP.store(now, Relaxed);
        sweep(host, now);
    }
    let started = RELOOK_STARTED.load(Relaxed);
    if started != 0
        && now.saturating_sub(started) < 180_000
        && now >= LAST_RELOOK.load(Relaxed) + 5_000
    {
        LAST_RELOOK.store(now, Relaxed);
        let waiting = RELOOK_SET.lock().unwrap_or_else(|e| e.into_inner()).len();
        tracing::warn!(
            made_due = RELOOK[0].load(Relaxed),
            same = RELOOK[1].load(Relaxed),
            found_changed = RELOOK[2].load(Relaxed),
            uploaded_again = RELOOK[3].load(Relaxed),
            left_to_draws_tabled = RELOOK[4].load(Relaxed),
            still_waiting = waiting,
            since_ms = now.saturating_sub(started),
            "flat: VICTORY_RELOOK_AT_S counters"
        );
    }
    if detect && now >= LAST.load(Relaxed) + 10_000 {
        LAST.store(now, Relaxed);
        let c = registry().census(crate::mosaic4::clock());
        if c.tracked > 0 {
            let dropped = [&SCREEN_GATE, &FACE_GATE, &MISSED_GATE, &RELOOK_GATE]
                .iter()
                .map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).dropped())
                .sum::<u64>();
            tracing::info!(
                tracked = c.tracked,
                of_zeros = c.zero,
                of_a_flat_word = c.flat,
                put_off_then_uploaded_as_it_was = c.as_is,
                write_watch_armed_at_upload = c.armed,
                judged = c.judged,
                still_blank_after_15_s = c.still_old,
                of_them_face_size = c.still_big,
                filled_and_not_found_now = c.unfound,
                uploads_tracked = COUNT[0].load(Relaxed),
                ended_by_a_picture_upload = COUNT[1].load(Relaxed),
                reads = COUNT[2].load(Relaxed),
                reads_still_blank = COUNT[3].load(Relaxed),
                filled_and_not_found_ever = COUNT[4].load(Relaxed),
                lines_dropped = dropped,
                "flat: census of the uploads from a blank source"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracked(r: &mut Registry, slot: u32, at: u64, len: u64, now: u64) {
        assert_eq!(
            r.uploaded(slot, (at, len), Source::Zero, 'A', now, None),
            Upload::Tracked
        );
    }

    #[test]
    fn the_relook_second_reads_seconds_with_a_fraction_and_zero_is_off() {
        assert_eq!(parse_relook(None), None);
        assert_eq!(parse_relook(Some("")), None);
        assert_eq!(parse_relook(Some("0")), None);
        assert_eq!(parse_relook(Some("-5")), None);
        assert_eq!(parse_relook(Some("nan")), None);
        assert_eq!(parse_relook(Some("abc")), None);
        assert_eq!(parse_relook(Some("140")), Some(140_000));
        assert_eq!(parse_relook(Some(" 12.5 ")), Some(12_500));
    }

    #[test]
    fn a_gate_lets_a_window_and_a_total_through() {
        let mut g = Gate::new(2, 1000, 3);
        assert!(g.allow(10));
        assert!(g.allow(20));
        assert!(!g.allow(30), "the window is used up");
        assert!(g.allow(1100), "a new window");
        assert!(!g.allow(1200), "the window again");
        assert!(!g.allow(2500), "three in all: the total is used up");
        assert_eq!(g.dropped(), 3);
    }

    #[test]
    fn a_blank_upload_is_tracked_and_a_picture_upload_ends_it() {
        let mut r = Registry::default();
        tracked(&mut r, 7, 0x1000, 0x10000, 100);
        assert_eq!(r.len(), 1);
        // The same memory still blank (a look that found nothing, a re-record): the moment of the first upload stays.
        assert_eq!(
            r.uploaded(7, (0x1000, 0x10000), Source::Flat, '-', 9000, None),
            Upload::Same
        );
        assert_eq!(r.tracks[&7].uploaded_ms, 100);
        assert_eq!(
            r.tracks[&7].watch, 'A',
            "an unasked watch does not clear the armed one"
        );
        // Another memory in the slot is another texture.
        assert_eq!(
            r.uploaded(7, (0x2000, 0x10000), Source::Zero, 'N', 9100, None),
            Upload::Tracked
        );
        assert_eq!(r.tracks[&7].uploaded_ms, 9100);
        assert_eq!(r.tracks[&7].watch, 'N');
        // A picture upload ends the track and says so once.
        assert_eq!(
            r.uploaded(7, (0x2000, 0x10000), Source::Picture, '-', 9200, None),
            Upload::Found
        );
        assert_eq!(
            r.uploaded(7, (0x2000, 0x10000), Source::Picture, '-', 9300, None),
            Upload::Nothing
        );
        assert_eq!(r.len(), 0);
    }

    #[test]
    fn a_put_off_that_was_uploaded_as_it_was_is_remembered_by_the_track() {
        let mut r = Registry::default();
        r.put_off_ended(3, true);
        r.put_off_ended(4, true);
        r.put_off_ended(4, false);
        tracked(&mut r, 3, 0x1000, 0x10000, 0);
        tracked(&mut r, 4, 0x2000, 0x10000, 0);
        assert!(r.tracks[&3].as_is);
        assert!(!r.tracks[&4].as_is, "filled during the wait: not as it was");
        // The mark is spent by the upload.
        assert_eq!(
            r.uploaded(3, (0x3000, 0x10000), Source::Zero, 'A', 10, None),
            Upload::Tracked
        );
        assert!(!r.tracks[&3].as_is);
    }

    #[test]
    fn the_sweep_takes_old_slots_in_turn_and_each_only_every_so_often() {
        let mut r = Registry::default();
        for slot in 1..=5 {
            tracked(&mut r, slot, 0x1000 * u64::from(slot), 0x10000, 0);
        }
        tracked(&mut r, 6, 0x7000, 0x10000, 40_000);
        // 20 s on: five old ones, the sixth is too young.
        assert_eq!(
            r.pick(20_000, 3, 15_000, 5_000)
                .iter()
                .map(|p| p.0)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(
            r.pick(20_000, 3, 15_000, 5_000)
                .iter()
                .map(|p| p.0)
                .collect::<Vec<_>>(),
            [4, 5, 1]
        );
        for slot in [1, 2, 3, 4, 5] {
            r.judged(slot, Some(Source::Zero), 20_000);
        }
        // Read a moment ago: none again until `every` has passed.
        assert!(r.pick(21_000, 9, 15_000, 5_000).is_empty());
        // 6 s on they are due again, in turn from the cursor (which stood at 2).
        let later: Vec<u32> = r
            .pick(26_000, 9, 15_000, 5_000)
            .iter()
            .map(|p| p.0)
            .collect();
        assert_eq!(later, [2, 3, 4, 5, 1]);
        for slot in [1, 2, 3, 4, 5] {
            r.judged(slot, Some(Source::Zero), 26_000);
        }
        // Read 14 s ago at most, and the sixth is too young until it is 15 s old (at 55 s).
        assert!(r.pick(40_000, 9, 15_000, 50_000).is_empty());
        assert_eq!(
            r.pick(55_000, 9, 15_000, 50_000)
                .iter()
                .map(|p| p.0)
                .collect::<Vec<_>>(),
            [6]
        );
    }

    #[test]
    fn a_read_says_still_blank_or_filled_and_not_found() {
        let mut r = Registry::default();
        tracked(&mut r, 1, 0x1000, 700_416, 0);
        tracked(&mut r, 2, 0x2000, 700_416, 0);
        tracked(&mut r, 3, 0x3000, 4_096, 0);
        assert_eq!(r.judged(1, Some(Source::Flat), 20_000).0, Verdict::Still);
        assert_eq!(
            r.judged(2, Some(Source::Picture), 20_000).0,
            Verdict::Missed
        );
        assert_eq!(
            r.judged(3, None, 20_000).0,
            Verdict::Quiet,
            "not mapped: nothing judged"
        );
        assert_eq!(
            r.judged(99, Some(Source::Zero), 20_000).0,
            Verdict::Quiet,
            "a slot that is not tracked"
        );
        r.said(1, 1);
        r.said(2, 2);
        assert_eq!(r.tracks[&1].said, 1);
        assert_eq!(r.tracks[&2].said, 2);
        let c = r.census(20_000);
        assert_eq!(
            c,
            Census {
                tracked: 3,
                zero: 3,
                flat: 0,
                as_is: 0,
                armed: 3,
                judged: 2,
                still_old: 1,
                still_big: 1,
                unfound: 1
            }
        );
        // A picture upload for the filled one ends it: the "not found" count drops with it.
        assert_eq!(
            r.uploaded(2, (0x2000, 700_416), Source::Picture, '-', 21_000, None),
            Upload::Found
        );
        assert_eq!(r.census(21_000).unfound, 0);
    }

    #[test]
    fn a_texture_that_went_is_forgotten() {
        let mut r = Registry::default();
        r.put_off_ended(1, true);
        tracked(&mut r, 2, 0x1000, 0x10000, 0);
        r.forget(2);
        r.forget(1);
        assert_eq!(r.len(), 0);
        assert!(r.as_is.is_empty());
    }

    #[test]
    fn the_forced_look_counts_each_slot_once_by_what_the_pass_did() {
        let before: Vec<u64> = RELOOK.iter().map(|c| c.load(Relaxed)).collect();
        let mut set: HashMap<u32, bool> = [(1, false), (2, false), (3, false), (4, false)]
            .into_iter()
            .collect();
        assert!(count_outcome(&mut set, 1, Outcome::Same));
        assert!(count_outcome(&mut set, 2, Outcome::Changed));
        assert!(
            count_outcome(&mut set, 2, Outcome::Changed),
            "changed again at the next pass: counted once"
        );
        assert!(count_outcome(&mut set, 2, Outcome::Uploaded));
        assert!(
            count_outcome(&mut set, 3, Outcome::Uploaded),
            "uploaded without a changed note: also changed"
        );
        assert!(count_outcome(&mut set, 4, Outcome::Tabled));
        assert!(
            !count_outcome(&mut set, 9, Outcome::Same),
            "a slot the forced look did not make due"
        );
        assert!(set.is_empty());
        let after: Vec<u64> = RELOOK.iter().map(|c| c.load(Relaxed)).collect();
        let delta: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        // (made due is not counted here), same, changed, uploaded, tabled. Other tests do not touch the counters.
        assert_eq!(delta, [0, 1, 2, 2, 1]);
    }

    #[test]
    fn what_a_memory_reads_as_is_zero_flat_or_picture() {
        const LEN: usize = 64 << 10;
        let zeros = vec![0u8; LEN];
        let flat = vec![0x5au8; LEN];
        let mut picture = vec![0u8; LEN];
        for (i, b) in picture.iter_mut().enumerate() {
            *b = (i.wrapping_mul(2_654_435_761) >> 13) as u8;
        }
        assert_eq!(classify(zeros.as_ptr() as u64, LEN as u64), Source::Zero);
        assert_eq!(classify(flat.as_ptr() as u64, LEN as u64), Source::Flat);
        assert_eq!(
            classify(picture.as_ptr() as u64, LEN as u64),
            Source::Picture
        );
    }

    #[test]
    fn the_switches_are_off_in_the_tests() {
        assert!(!detect_on());
        assert_eq!(relook_at_ms(), None);
        // The hooks of the pass cost nothing and change nothing while the forced look is not active.
        relooked(1, Outcome::Same);
        relook_found(1, None, false);
        assert_eq!(roll_cycle_ms(), None);
        assert!(roll_timer(1).is_none());
    }

    #[test]
    fn the_roll_batch_follows_the_cycle_and_is_capped_without_a_burst_after_a_stall() {
        // 24,000 slots in 20 s: 1,200 a second, 60 in 50 ms.
        let (take, owed) = roll_batch(24_000, 20_000, 50, 0.0);
        assert_eq!((take, owed), (60, 0.0));
        // A fraction is carried: 12 slots in a cycle of 1.2 s is 0.5 a pass of 50 ms, one every two passes.
        let (take, owed) = roll_batch(12, 1_200, 50, 0.0);
        assert_eq!(take, 0);
        let (take, owed2) = roll_batch(12, 1_200, 50, owed);
        assert_eq!(take, 1);
        assert!(owed2 < 1e-9, "{owed2}");
        // A stall of 3 s: the cap, and nothing carried.
        assert_eq!(
            roll_batch(24_000, 20_000, 3_000, 0.0),
            (ROLL_MAX_PER_PASS, 0.0)
        );
        assert_eq!(roll_batch(0, 20_000, 50, 0.0), (0, 0.0));
        assert_eq!(roll_batch(10, 0, 50, 0.0), (0, 0.0));
    }

    #[test]
    fn the_roll_cursor_walks_the_slots_in_turn_and_wraps() {
        assert_eq!(roll_next(0, 10, 4), (0..4, 4, false));
        assert_eq!(roll_next(4, 10, 4), (4..8, 8, false));
        assert_eq!(roll_next(8, 10, 4), (8..10, 0, true));
        assert_eq!(roll_next(0, 10, 10), (0..10, 0, true));
        assert_eq!(
            roll_next(50, 10, 4),
            (10..10, 0, true),
            "a shorter snapshot than the cursor"
        );
        assert_eq!(roll_next(0, 0, 4), (0..0, 0, true));
    }

    #[test]
    fn the_roll_counts_into_its_own_counters_and_the_class_once() {
        let counters: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
        let mut set: HashMap<u32, bool> =
            [(1, false), (2, false), (3, false)].into_iter().collect();
        assert!(count_outcome_in(&mut set, &counters, 1, Outcome::Same));
        assert!(count_outcome_in(&mut set, &counters, 2, Outcome::Changed));
        assert!(count_outcome_in(&mut set, &counters, 2, Outcome::Uploaded));
        assert!(count_outcome_in(&mut set, &counters, 3, Outcome::Tabled));
        assert!(!count_outcome_in(&mut set, &counters, 9, Outcome::Same));
        let got: Vec<u64> = counters.iter().map(|c| c.load(Relaxed)).collect();
        assert_eq!(got, [0, 1, 1, 1, 1]);
        // The roll's own table forgets a finished slot and its class.
        let mut roll = Roll::default();
        roll.set.insert(5, false);
        roll.class.insert(5, 2);
        roll.outcome(5, Outcome::Same);
        assert!(roll.set.is_empty() && roll.class.is_empty());
    }
}

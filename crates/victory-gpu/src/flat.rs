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
        roll.outcome(index, outcome, crate::host::now_ms());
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
pub(crate) fn relook_found(index: u32, memory: Option<(u64, u64)>, on_screen: Option<bool>) {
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

// ---- VICTORY_RELOOK_ROLL (TEXDEBT1, TEXDEBT1B) ----

/// `VICTORY_RELOOK_ROLL=<s>`: seconds for the roll to compare every placed slot once (may have a fraction; 0 or text: off).
pub(crate) fn roll_cycle_ms() -> Option<u64> {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    *AT.get_or_init(|| parse_relook(std::env::var("VICTORY_RELOOK_ROLL").ok().as_deref()))
}

/// Whether the uploads describe their textures (format, size: `info_of`): the detector or the roll asked.
pub(crate) fn describing() -> bool {
    detect_on() || roll_cycle_ms().is_some()
}

/// The roll never makes more than this many slots due in one pass, and not more than the bytes of their spans that the
/// time since the last batch allows (`ROLL_BYTES_PER_S`, between the least and the most of a pass: the spans are at full
/// size, so this over-counts a texture that holds only its small levels).
pub(crate) const ROLL_MAX_PER_PASS: usize = 512;
pub(crate) const ROLL_BYTES_PER_S: u64 = 256 << 20;
pub(crate) const ROLL_BYTES_LEAST: u64 = 4 << 20;
pub(crate) const ROLL_BYTES_MOST: u64 = 64 << 20;
/// No batch while this many slots of the roll wait for the pass, or while the queue, minus the roll's own slots, had this
/// many slots due at the last pass (a load, a card with no room: the roll is a background class).
pub(crate) const ROLL_MAX_WAITING: usize = 2048;
pub(crate) const ROLL_MAX_DUE: u64 = 256;
/// The least gap between two batches (ms).
pub(crate) const ROLL_GAP_MS: u64 = 50;
/// The time the pass spends on slots of the roll, at most (ns); the rest are left due for the next pass.
pub(crate) const ROLL_PASS_NS: u64 = 4_000_000;
/// A slot the roll uploaded is compared whole again this long after (ms): a title still writing outside the three windows
/// of the gate shows as a difference.
pub(crate) const ROLL_VERIFY_MS: u64 = 1_000;
/// An entry the pass has not finished is dropped after two cycles, and at least this long (ms).
pub(crate) const ROLL_EXPIRE_MIN_MS: u64 = 10_000;
/// The most of the slots the byte cap left that are carried to the next batch.
const ROLL_OWED_MOST: f64 = 64.0;

static ROLL_ACTIVE: AtomicBool = AtomicBool::new(false);
static ROLL: LazyLock<Mutex<Roll>> = LazyLock::new(|| Mutex::new(Roll::default()));
static ROLL_GATE: Mutex<Gate> = Mutex::new(Gate::new(5, 10_000, 100));
/// What the pass has spent on slots of the roll since the last batch (ns).
static ROLL_PASS: AtomicU64 = AtomicU64::new(0);

/// Counters of the roll: made due, same, found changed, uploaded again, left to the draws (tabled).
pub(crate) static ROLL_COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const M_SCREEN_YES: usize = 0;
/// 1..=4: changed, by the path that should have had them (armed / not x followed / ended).
const M_CLASS: usize = 1;
const M_CYCLES: usize = 5;
const M_BATCHES: usize = 6;
const M_SKIP_WAITING: usize = 7;
const M_NS: usize = 8;
const M_SCREEN_NO: usize = 9;
const M_SCREEN_UNKNOWN: usize = 10;
const M_SKIP_LOAD: usize = 11;
const M_EXPIRED: usize = 12;
const M_DEAD: usize = 13;
const M_VERIFY_MADE: usize = 14;
const M_VERIFY_SAME: usize = 15;
const M_VERIFY_UPLOADED: usize = 16;
const M_TURNS_TIME: usize = 17;
const M_TURNS_BAKING: usize = 18;
const M_MAX_PASS_NS: usize = 19;
const M_WAITING_MEMORY: usize = 20;
const M_LEN: usize = 21;
pub(crate) static ROLL_MORE: [AtomicU64; M_LEN] = [const { AtomicU64::new(0) }; M_LEN];

/// What the pass has to say of a slot the roll made due.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// The pass found its memory differing.
    changed: bool,
    /// The path that should have had it (see `texture_slots_roll`).
    class: u8,
    /// When it was made due (ms).
    made_ms: u64,
    /// A whole compare after an upload of the roll, not a roll of its own.
    verify: bool,
    /// Where its texture starts and the bytes of its span.
    span: (u64, u64),
}

/// The slots `texture_slots_roll` made due, and what it left out.
#[derive(Default)]
pub(crate) struct Made {
    /// Each slot with the class of the path that should have had it.
    pub made: Vec<(u32, u8)>,
    /// Slots of the snapshot that no longer hold a placed view of the texture at its address.
    pub dead: usize,
    /// Slots in the middle of a wait for their memory.
    pub waiting: usize,
}

/// The slots of `batch` that are still where the snapshot saw them (`here(slot, start)`), and how many are not.
pub(crate) fn alive_of(
    batch: &[(u32, u64, u64)],
    here: impl Fn(u32, u64) -> bool,
) -> (Vec<u32>, usize) {
    let alive: Vec<u32> = batch
        .iter()
        .filter(|t| here(t.0, t.1))
        .map(|t| t.0)
        .collect();
    let dead = batch.len() - alive.len();
    (alive, dead)
}

/// What the roll keeps between passes.
#[derive(Default)]
pub(crate) struct Roll {
    /// The placed slots of this cycle (a snapshot taken when it began: slot, address, bytes) and the next one to take.
    slots: Vec<(u32, u64, u64)>,
    cursor: usize,
    /// The moment of the last batch (0: none yet), of the last prune, and the fraction of a slot owed.
    last_ms: u64,
    last_prune: u64,
    owed: f64,
    /// Slots made due that the pass has not finished.
    set: HashMap<u32, Entry>,
    /// Slots the roll uploaded, to compare whole again at the moment given.
    verify: Vec<(u64, (u32, u64, u64))>,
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

/// The next slots from `cursor`: at most `count` of them and, after the first, as many as their bytes add up to
/// `bytes`; the range, the cursor after it and whether the cycle ended.
pub(crate) fn roll_take(
    slots: &[(u32, u64, u64)],
    cursor: usize,
    count: usize,
    bytes: u64,
) -> (std::ops::Range<usize>, usize, bool) {
    let from = cursor.min(slots.len());
    let mut to = from;
    let mut sum = 0u64;
    while to < slots.len() && to - from < count && (to == from || sum < bytes) {
        sum = sum.saturating_add(slots[to].2);
        to += 1;
    }
    (
        from..to,
        if to >= slots.len() { 0 } else { to },
        to >= slots.len(),
    )
}

impl Roll {
    /// The pass looked at `index` and `outcome` at `now`.
    fn outcome(&mut self, index: u32, outcome: Outcome, now: u64) {
        let Some(e) = self.set.get_mut(&index).copied() else {
            return;
        };
        let more = |i: usize| ROLL_MORE[i].fetch_add(1, Relaxed);
        if e.verify {
            match outcome {
                Outcome::Same => {
                    self.set.remove(&index);
                    more(M_VERIFY_SAME);
                }
                Outcome::Changed => {
                    if let Some(e) = self.set.get_mut(&index) {
                        e.changed = true;
                    }
                }
                Outcome::Uploaded => {
                    self.set.remove(&index);
                    more(M_VERIFY_UPLOADED);
                }
                Outcome::Tabled => {
                    self.set.remove(&index);
                }
            }
            return;
        }
        match outcome {
            Outcome::Same => {
                self.set.remove(&index);
                ROLL_COUNT[1].fetch_add(1, Relaxed);
            }
            Outcome::Changed => {
                if !e.changed {
                    if let Some(e) = self.set.get_mut(&index) {
                        e.changed = true;
                    }
                    ROLL_COUNT[2].fetch_add(1, Relaxed);
                    more(M_CLASS + usize::from(e.class.min(3)));
                }
            }
            Outcome::Uploaded => {
                self.set.remove(&index);
                if !e.changed {
                    ROLL_COUNT[2].fetch_add(1, Relaxed);
                    more(M_CLASS + usize::from(e.class.min(3)));
                }
                ROLL_COUNT[3].fetch_add(1, Relaxed);
                self.verify
                    .push((now + ROLL_VERIFY_MS, (index, e.span.0, e.span.1)));
            }
            Outcome::Tabled => {
                self.set.remove(&index);
                ROLL_COUNT[4].fetch_add(1, Relaxed);
            }
        }
    }
}

/// One pass of the roll, without the host: expires the entries the pass never finished, makes the slots of the last
/// uploads due for their whole compare, and makes the next batch of the snapshot due (`make_due`). `due_now` is the
/// queue's count of slots due at the last pass. `placed` takes a new snapshot when a cycle begins.
pub(crate) fn roll_step(
    roll: &mut Roll,
    now: u64,
    cycle_ms: u64,
    due_now: u64,
    placed: impl FnOnce() -> Vec<(u32, u64, u64)>,
    mut make_due: impl FnMut(&[(u32, u64, u64)]) -> Made,
) {
    let more = |i: usize, n: usize| ROLL_MORE[i].fetch_add(n as u64, Relaxed);
    if roll.last_ms == 0 {
        roll.last_ms = now.max(1);
        return;
    }
    // An entry the pass never finished (released, read through a table, not mapped, held for room, not a texture) goes
    // after two cycles: nothing else would ever take it out.
    if now >= roll.last_prune + 1_000 {
        roll.last_prune = now;
        let expire = (2 * cycle_ms).max(ROLL_EXPIRE_MIN_MS);
        let before = roll.set.len();
        roll.set
            .retain(|_, e| now.saturating_sub(e.made_ms) < expire);
        more(M_EXPIRED, before - roll.set.len());
    }
    // The whole compare after an upload of the roll.
    if roll.verify.iter().any(|v| v.0 <= now) {
        let (ready, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut roll.verify)
            .into_iter()
            .partition(|v| v.0 <= now);
        roll.verify = wait;
        let batch: Vec<(u32, u64, u64)> = ready.into_iter().map(|v| v.1).collect();
        let made = make_due(&batch);
        more(M_VERIFY_MADE, made.made.len());
        more(M_DEAD, made.dead);
        for (slot, class) in made.made {
            let span = batch
                .iter()
                .find(|t| t.0 == slot)
                .map_or((0, 0), |t| (t.1, t.2));
            roll.set.insert(
                slot,
                Entry {
                    changed: false,
                    class,
                    made_ms: now,
                    verify: true,
                    span,
                },
            );
        }
    }
    let elapsed = now.saturating_sub(roll.last_ms);
    if elapsed < ROLL_GAP_MS {
        return;
    }
    roll.last_ms = now;
    if roll.set.len() > ROLL_MAX_WAITING {
        more(M_SKIP_WAITING, 1);
        roll.owed = 0.0;
        return;
    }
    if due_now.saturating_sub(roll.set.len() as u64) >= ROLL_MAX_DUE {
        more(M_SKIP_LOAD, 1);
        roll.owed = 0.0;
        return;
    }
    if roll.slots.is_empty() {
        roll.slots = placed();
        roll.cursor = 0;
    }
    let (take, owed) = roll_batch(roll.slots.len(), cycle_ms, elapsed, roll.owed);
    roll.owed = owed;
    if take == 0 {
        return;
    }
    let bytes =
        (ROLL_BYTES_PER_S.saturating_mul(elapsed) / 1_000).clamp(ROLL_BYTES_LEAST, ROLL_BYTES_MOST);
    let (range, cursor, ended) = roll_take(&roll.slots, roll.cursor, take, bytes);
    // What the byte cap kept back is owed to the next batch, to a bound.
    roll.owed = (roll.owed + (take - range.len()) as f64).min(ROLL_OWED_MOST);
    roll.cursor = cursor;
    let batch: Vec<(u32, u64, u64)> = roll.slots[range]
        .iter()
        .filter(|t| !roll.set.contains_key(&t.0))
        .copied()
        .collect();
    if ended {
        roll.slots = Vec::new();
        more(M_CYCLES, 1);
    }
    let made = make_due(&batch);
    more(M_BATCHES, 1);
    more(M_DEAD, made.dead);
    more(M_WAITING_MEMORY, made.waiting);
    ROLL_COUNT[0].fetch_add(made.made.len() as u64, Relaxed);
    for (slot, class) in made.made {
        let span = batch
            .iter()
            .find(|t| t.0 == slot)
            .map_or((0, 0), |t| (t.1, t.2));
        roll.set.insert(
            slot,
            Entry {
                changed: false,
                class,
                made_ms: now,
                verify: false,
                span,
            },
        );
    }
}

/// One pass of the roll on the host heap.
pub(crate) fn roll_tick(
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    now: u64,
    cycle_ms: u64,
) {
    // What the pass before spent on slots of the roll.
    let last = ROLL_PASS.swap(0, Relaxed);
    ROLL_MORE[M_MAX_PASS_NS].fetch_max(last, Relaxed);
    let due_now = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Relaxed);
    {
        let mut roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
        roll_step(
            &mut roll,
            now,
            cycle_ms,
            due_now,
            || host.texture_slots_placed(),
            |batch| host.texture_slots_roll(batch, frame),
        );
    }
    ROLL_ACTIVE.store(true, Relaxed);
    static LAST_LINE: AtomicU64 = AtomicU64::new(0);
    if now >= LAST_LINE.load(Relaxed) + 10_000 {
        let first = LAST_LINE.swap(now, Relaxed) == 0;
        if !first {
            let waiting = ROLL.lock().unwrap_or_else(|e| e.into_inner()).set.len();
            let ns = ROLL_MORE[M_NS].load(Relaxed);
            let more = |i: usize| ROLL_MORE[i].load(Relaxed);
            let (same, changed, tabled) = (
                ROLL_COUNT[1].load(Relaxed),
                ROLL_COUNT[2].load(Relaxed),
                ROLL_COUNT[4].load(Relaxed),
            );
            tracing::info!(
                cycle_ms,
                made_due = ROLL_COUNT[0].load(Relaxed),
                compared = same + changed + tabled,
                same,
                found_changed = changed,
                uploaded_again = ROLL_COUNT[3].load(Relaxed),
                left_to_draws_tabled = tabled,
                changed_on_screen = more(M_SCREEN_YES),
                changed_not_on_screen = more(M_SCREEN_NO),
                changed_screen_unknown = more(M_SCREEN_UNKNOWN),
                changed_armed_followed = more(M_CLASS),
                changed_armed_follow_ended = more(M_CLASS + 1),
                changed_unarmed_followed = more(M_CLASS + 2),
                changed_unarmed_follow_ended = more(M_CLASS + 3),
                verify_made = more(M_VERIFY_MADE),
                verify_same = more(M_VERIFY_SAME),
                verify_found_changed_and_uploaded = more(M_VERIFY_UPLOADED),
                cycles = more(M_CYCLES),
                batches = more(M_BATCHES),
                batches_skipped_for_waiting = more(M_SKIP_WAITING),
                batches_skipped_for_load = more(M_SKIP_LOAD),
                expired = more(M_EXPIRED),
                dead_in_snapshot = more(M_DEAD),
                left_waiting_for_memory = more(M_WAITING_MEMORY),
                turns_left_for_time = more(M_TURNS_TIME),
                turns_left_for_baking = more(M_TURNS_BAKING),
                still_waiting = waiting,
                max_pass_ms_on_rolled_slots = more(M_MAX_PASS_NS) as f64 / 1e6,
                ms_in_pass_total = ns / 1_000_000,
                ms_in_pass_per_process_s = ns as f64 / 1e6 / (now.max(1) as f64 / 1e3),
                frame,
                "flat: VICTORY_RELOOK_ROLL counters"
            );
        }
    }
}

/// Counts where a texture found changed stands: on screen by the room's note (`Tiled::onscreen`), not, or unknown (no
/// host copy made level by level to ask).
fn tally_screen(on_screen: Option<bool>) {
    let i = match on_screen {
        Some(true) => M_SCREEN_YES,
        Some(false) => M_SCREEN_NO,
        None => M_SCREEN_UNKNOWN,
    };
    ROLL_MORE[i].fetch_add(1, Relaxed);
}

/// `Some(true)` etc. as a word for a line.
fn tri(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    }
}

/// The pass found a slot of the roll changed: counted (on screen by the room's note), a few lines about the textures.
fn roll_found(index: u32, memory: Option<(u64, u64)>, on_screen: Option<bool>) {
    let first = {
        let mut roll = ROLL.lock().unwrap_or_else(|e| e.into_inner());
        let first = roll
            .set
            .get(&index)
            .is_some_and(|e| !e.verify && !e.changed);
        roll.outcome(index, Outcome::Changed, crate::host::now_ms());
        first
    };
    if !first {
        return;
    }
    tally_screen(on_screen);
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
        on_screen = tri(on_screen),
        "flat: VICTORY_RELOOK_ROLL: the memory of this texture differs from what was uploaded (found by the roll)"
    );
}

/// Times the pass's work on a slot of the roll: dropped at the end of its turn, adds the time to the counters.
pub(crate) struct RollTimer(std::time::Instant);

impl Drop for RollTimer {
    fn drop(&mut self) {
        let ns = self.0.elapsed().as_nanos() as u64;
        ROLL_MORE[M_NS].fetch_add(ns, Relaxed);
        ROLL_PASS.fetch_add(ns, Relaxed);
    }
}

/// What the pass does with a due slot as far as the roll is concerned.
pub(crate) enum Turn {
    /// Not a slot of the roll: as always.
    Free,
    /// A slot of the roll the pass leaves due for now (a bake's pass, or the time for the rolled slots is used up).
    Skip,
    /// A slot of the roll: its time is counted until the guard drops.
    Timed(RollTimer),
}

/// The turn of slot `index` in a pass (`baking`: a decoration bake's pass, which has no stable gate and must not serve the
/// roll).
pub(crate) fn roll_turn(index: u32, baking: bool) -> Turn {
    if !ROLL_ACTIVE.load(Relaxed) {
        return Turn::Free;
    }
    let rolled = ROLL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set
        .contains_key(&index);
    if !rolled {
        return Turn::Free;
    }
    turn_of(baking, ROLL_PASS.load(Relaxed))
}

fn turn_of(baking: bool, spent_ns: u64) -> Turn {
    if baking {
        ROLL_MORE[M_TURNS_BAKING].fetch_add(1, Relaxed);
        Turn::Skip
    } else if spent_ns >= ROLL_PASS_NS {
        ROLL_MORE[M_TURNS_TIME].fetch_add(1, Relaxed);
        Turn::Skip
    } else {
        Turn::Timed(RollTimer(std::time::Instant::now()))
    }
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
        relook_found(1, None, None);
        assert_eq!(roll_cycle_ms(), None);
        assert!(!describing());
        assert!(matches!(roll_turn(1, false), Turn::Free));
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

    // The roll's tests share its counters (process statics): one at a time, and by their change.
    static ROLL_TEST: Mutex<()> = Mutex::new(());

    fn roll_lock() -> MutexGuard<'static, ()> {
        ROLL_TEST.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn m(i: usize) -> u64 {
        ROLL_MORE[i].load(Relaxed)
    }

    fn snap(n: u32) -> Vec<(u32, u64, u64)> {
        (0..n)
            .map(|i| (i, 0x10000 * (u64::from(i) + 1), 0x1000))
            .collect()
    }

    fn made_all(batch: &[(u32, u64, u64)]) -> Made {
        Made {
            made: batch.iter().map(|t| (t.0, 0)).collect(),
            dead: 0,
            waiting: 0,
        }
    }

    fn rolling() -> Roll {
        Roll {
            last_ms: 1,
            ..Roll::default()
        }
    }

    fn entry(made_ms: u64, class: u8) -> Entry {
        Entry {
            changed: false,
            class,
            made_ms,
            verify: false,
            span: (0x7000, 0x3000),
        }
    }

    #[test]
    fn the_roll_takes_slots_by_count_and_by_bytes_and_wraps() {
        let s: Vec<(u32, u64, u64)> = (0..10).map(|i| (i, 0, 100)).collect();
        assert_eq!(roll_take(&s, 0, 4, u64::MAX), (0..4, 4, false));
        assert_eq!(roll_take(&s, 4, 4, u64::MAX), (4..8, 8, false));
        assert_eq!(roll_take(&s, 8, 4, u64::MAX), (8..10, 0, true));
        assert_eq!(
            roll_take(&s, 0, 10, 250),
            (0..3, 3, false),
            "the bytes cut the batch"
        );
        assert_eq!(
            roll_take(&s, 0, 10, 0),
            (0..1, 1, false),
            "one slot at least"
        );
        assert_eq!(
            roll_take(&s, 50, 4, u64::MAX),
            (10..10, 0, true),
            "a shorter snapshot than the cursor"
        );
        assert_eq!(roll_take(&[], 0, 4, 100), (0..0, 0, true));
    }

    #[test]
    fn the_alive_slots_are_the_ones_still_where_the_snapshot_saw_them() {
        let batch = [(1, 10, 0), (2, 20, 0), (3, 30, 0)];
        let (alive, dead) = alive_of(&batch, |slot, start| {
            slot != 2 && start == u64::from(slot) * 10
        });
        assert_eq!((alive, dead), (vec![1, 3], 1));
        // A slot that moved to another texture is dead as well.
        let (alive, dead) = alive_of(&batch, |_, start| start != 30);
        assert_eq!((alive, dead), (vec![1, 2], 1));
    }

    #[test]
    fn entries_the_pass_never_finishes_expire_and_do_not_latch_the_roll() {
        let _g = roll_lock();
        let mut r = rolling();
        for i in 0..3000u32 {
            r.set.insert(i, entry(0, 0));
        }
        let (skip, expired, batches) = (m(M_SKIP_WAITING), m(M_EXPIRED), m(M_BATCHES));
        let mut called = 0;
        roll_step(
            &mut r,
            1_100,
            30_000,
            0,
            || snap(10),
            |b| {
                called += 1;
                made_all(b)
            },
        );
        assert_eq!(called, 0, "more than 2,048 wait: no batch");
        assert_eq!(m(M_SKIP_WAITING) - skip, 1);
        assert_eq!(r.set.len(), 3000, "not old enough to expire yet");
        // Two cycles on (60 s) they are gone and the roll goes on.
        roll_step(
            &mut r,
            61_000,
            30_000,
            0,
            || snap(10_000),
            |b| {
                called += 1;
                made_all(b)
            },
        );
        assert_eq!(m(M_EXPIRED) - expired, 3000);
        assert_eq!(called, 1);
        assert_eq!(m(M_BATCHES) - batches, 1);
        assert_eq!(
            r.set.len(),
            ROLL_MAX_PER_PASS,
            "a batch after a long stall is the cap, no more"
        );
        // And a short cycle expires after 10 s at least.
        let mut r = rolling();
        r.set.insert(1, entry(1_000, 0));
        roll_step(&mut r, 5_000, 1_000, u64::MAX, Vec::new, |_| {
            panic!("loaded")
        });
        assert!(r.set.contains_key(&1), "5 s: not yet");
        roll_step(&mut r, 11_100, 1_000, u64::MAX, Vec::new, |_| {
            panic!("loaded")
        });
        assert!(r.set.is_empty(), "past 10 s");
    }

    #[test]
    fn a_batch_counts_the_dead_and_the_waiting_slots_and_keeps_the_class_of_the_made_ones() {
        let _g = roll_lock();
        let mut r = rolling();
        let (dead, waiting, made) = (m(M_DEAD), m(M_WAITING_MEMORY), ROLL_COUNT[0].load(Relaxed));
        // A cycle of 1 s over 4 slots: 3 slots in the 999 ms since the start.
        roll_step(
            &mut r,
            1_000,
            1_000,
            0,
            || snap(4),
            |b| {
                assert_eq!(b.len(), 3);
                Made {
                    made: vec![(1, 2)],
                    dead: 2,
                    waiting: 1,
                }
            },
        );
        assert_eq!(m(M_DEAD) - dead, 2);
        assert_eq!(m(M_WAITING_MEMORY) - waiting, 1);
        assert_eq!(ROLL_COUNT[0].load(Relaxed) - made, 1);
        assert_eq!(r.set[&1].class, 2);
        assert!(!r.set[&1].verify);
        assert_eq!(
            r.set[&1].span,
            (0x20000, 0x1000),
            "the span of the snapshot"
        );
    }

    #[test]
    fn no_batch_while_the_queue_has_its_own_load_and_slots_already_waiting_are_not_made_again() {
        let _g = roll_lock();
        let mut r = rolling();
        let load = m(M_SKIP_LOAD);
        roll_step(&mut r, 1_000, 1_000, 300, || snap(4), |_| panic!("a load"));
        assert_eq!(m(M_SKIP_LOAD) - load, 1);
        // The roll's own slots in the queue do not count as a load: 300 due, 100 of them the roll's.
        for i in 0..100u32 {
            r.set.insert(100 + i, entry(2_000, 0));
        }
        r.set.insert(1, entry(2_000, 0));
        let mut seen = Vec::new();
        roll_step(
            &mut r,
            2_000,
            1_000,
            300,
            || snap(4),
            |b| {
                seen = b.iter().map(|t| t.0).collect();
                made_all(b)
            },
        );
        assert!(
            !seen.is_empty() && !seen.contains(&1),
            "slot 1 is waiting already: {seen:?}"
        );
    }

    #[test]
    fn a_slot_the_roll_uploaded_is_compared_whole_a_second_later_and_once() {
        let _g = roll_lock();
        let mut r = rolling();
        r.set.insert(7, entry(1_000, 1));
        let (class, uploaded, made, same, again) = (
            m(M_CLASS + 1),
            ROLL_COUNT[3].load(Relaxed),
            m(M_VERIFY_MADE),
            m(M_VERIFY_SAME),
            m(M_VERIFY_UPLOADED),
        );
        r.outcome(7, Outcome::Uploaded, 5_000);
        assert!(r.set.is_empty());
        assert_eq!(r.verify, [(6_000, (7, 0x7000, 0x3000))]);
        assert_eq!(
            m(M_CLASS + 1) - class,
            1,
            "uploaded without a changed note: counted once, by its class"
        );
        assert_eq!(ROLL_COUNT[3].load(Relaxed) - uploaded, 1);
        // Not yet.
        roll_step(&mut r, 5_500, 30_000, u64::MAX, Vec::new, |_| {
            panic!("not due")
        });
        // Due: made due with its own span, as a verify.
        let mut batches = Vec::new();
        roll_step(&mut r, 6_000, 30_000, u64::MAX, Vec::new, |b| {
            batches.push(b.to_vec());
            made_all(b)
        });
        assert_eq!(batches, [vec![(7, 0x7000, 0x3000)]]);
        assert!(r.verify.is_empty());
        assert!(r.set[&7].verify);
        assert_eq!(r.set[&7].span, (0x7000, 0x3000));
        assert_eq!(m(M_VERIFY_MADE) - made, 1);
        // Found changed again by the whole compare and uploaded: counted as such, and not verified again.
        r.outcome(7, Outcome::Changed, 6_100);
        r.outcome(7, Outcome::Uploaded, 6_200);
        assert_eq!(m(M_VERIFY_UPLOADED) - again, 1);
        assert!(r.set.is_empty() && r.verify.is_empty());
        // The other way: the same.
        r.set.insert(
            8,
            Entry {
                verify: true,
                ..entry(6_000, 0)
            },
        );
        r.outcome(8, Outcome::Same, 6_300);
        assert_eq!(m(M_VERIFY_SAME) - same, 1);
        assert!(r.set.is_empty());
    }

    #[test]
    fn a_slot_found_changed_counts_its_class_once_and_the_tabled_ones_are_left_to_the_draws() {
        let _g = roll_lock();
        let mut r = rolling();
        r.set.insert(4, entry(1_000, 3));
        r.set.insert(5, entry(1_000, 0));
        let (class, found, tabled) = (
            m(M_CLASS + 3),
            ROLL_COUNT[2].load(Relaxed),
            ROLL_COUNT[4].load(Relaxed),
        );
        r.outcome(4, Outcome::Changed, 2_000);
        r.outcome(4, Outcome::Changed, 2_050);
        assert_eq!(m(M_CLASS + 3) - class, 1);
        assert_eq!(ROLL_COUNT[2].load(Relaxed) - found, 1);
        r.outcome(4, Outcome::Uploaded, 2_100);
        assert_eq!(
            ROLL_COUNT[2].load(Relaxed) - found,
            1,
            "uploaded after a changed note: not counted twice"
        );
        assert_eq!(r.verify.len(), 1, "an upload of the roll is verified");
        r.outcome(5, Outcome::Tabled, 2_100);
        assert_eq!(ROLL_COUNT[4].load(Relaxed) - tabled, 1);
        assert_eq!(r.verify.len(), 1, "a tabled slot was not uploaded");
        r.outcome(9, Outcome::Same, 2_100);
    }

    #[test]
    fn where_a_changed_texture_stands_on_screen_is_counted_apart_from_unknown() {
        let _g = roll_lock();
        let before = [m(M_SCREEN_YES), m(M_SCREEN_NO), m(M_SCREEN_UNKNOWN)];
        tally_screen(Some(true));
        tally_screen(Some(false));
        tally_screen(Some(false));
        tally_screen(None);
        let after = [m(M_SCREEN_YES), m(M_SCREEN_NO), m(M_SCREEN_UNKNOWN)];
        assert_eq!(
            [
                after[0] - before[0],
                after[1] - before[1],
                after[2] - before[2]
            ],
            [1, 2, 1]
        );
        assert_eq!(
            (tri(Some(true)), tri(Some(false)), tri(None)),
            ("yes", "no", "unknown")
        );
    }

    #[test]
    fn a_bake_pass_and_a_spent_pass_leave_the_slots_of_the_roll_due() {
        let _g = roll_lock();
        let (baking, time) = (m(M_TURNS_BAKING), m(M_TURNS_TIME));
        assert!(matches!(turn_of(true, 0), Turn::Skip));
        assert!(matches!(turn_of(false, ROLL_PASS_NS), Turn::Skip));
        assert!(matches!(turn_of(false, ROLL_PASS_NS - 1), Turn::Timed(_)));
        assert_eq!((m(M_TURNS_BAKING) - baking, m(M_TURNS_TIME) - time), (1, 1));
    }
}

//! What a list's readiness memos depend on: one epoch of everything and a generation for each texture
//! (`VICTORY_EPOCH_TARGETED`).
//!
//! A host list keeps notes of what it brought up to date for a draw's views: a shader view of a record (`draw/ready.rs`,
//! `VICTORY_TABLE_READY`), a record a list's table made (`Listed::ready`), an entry of an overlay base, a fresh table all
//! of whose entries a reader had made ready (`FreshTable`). Every note says "and nothing in the list changed since",
//! and used to mean it with ONE number, the list's epoch, which every change took to a new value: the first use of any
//! texture, any change of a texture's state, a twin's use, a copy of title memory. A list of ~600 calls uses ~100
//! textures, so ~100 first uses alone end every note of the list ~100 times, though what a note about a buffer's view
//! (or a note about texture A) says does not depend on texture B at all.
//!
//! Two clocks instead of one:
//! * the **global** epoch moves for what may touch anything: the list's reset, a deferred step that may write title
//!   memory (`defer`, `defer_copy`, `place_copy`);
//! * a **generation per texture** (1,024 buckets of the host copy's address: two textures in one bucket only end each
//!   other's notes, never keep one that should end) moves for what concerns one texture: its first use in the list, a
//!   change of its state, a barrier of ours on it, its depth twin's use.
//! A note is a [`Stamp`]: the global epoch, and the largest generation among the textures its view depends on
//! ([`Deps`]: at most two, the view's own host copy and the copy it aliases; a buffer's view depends on none; a view
//! whose dependencies are not known to be these, [`Deps::UNSCOPED`], depends on everything: it holds only while
//! [`Gens::all`] is the same). Generations are numbers from one counter, never reused, so a bump of a bucket
//! always raises the largest and a note cannot see "the same" after a change.
//!
//! The old rule is the same machinery with every bump taking [`Gens::all`] and the stamp comparing only that (the switch
//! off: a stamp made in one mode never holds in the other, so the A/B can flip it at any instant).
//! Census: bumps by cause per list, notes lost because the epoch moved (by the cause of the latest bump) and, with
//! the switch off, how many of those the targeted rule would have kept.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// Buckets of texture generations (a power of two, 2^10).
pub(crate) const BUCKETS: usize = 1 << 10;

/// What moved an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Cause {
    /// The list begins again.
    Reset,
    /// A deferred step of unknown reach (`HostList::defer`).
    Defer,
    /// A copy of title memory deferred to submission.
    CopyDeferred,
    /// A copy of title memory made at its place in the list.
    PlaceCopy,
    /// The list's first use of a texture.
    TextureFirstUse,
    /// A texture's state changed in the list.
    TextureState,
    /// A barrier of ours on a texture (`HostList::settle`).
    Settle,
    /// A depth twin was used (copied, brought up to date, settled).
    TwinUse,
    /// A draw wrote a depth twin.
    TwinsWritten,
}

/// How many causes there are.
pub(crate) const CAUSES: usize = 9;

const NAMES: [&str; CAUSES] = [
    "reset",
    "deferred step",
    "deferred copy",
    "placed copy",
    "texture first use",
    "texture state",
    "settle",
    "twin use",
    "twin written",
];

/// Who asked a stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Use {
    /// An entry of the readiness memo (`draw::ready::Memo`).
    Entry,
    /// A table made afresh and found again (`FreshTable`).
    Table,
    /// A record a list's table made (`Listed::ready`).
    Listed,
    /// An entry of an overlay base.
    Overlay,
}

const USES: usize = 4;
const USE_NAMES: [&str; USES] = ["entries", "tables", "listed records", "overlay entries"];

/// `VICTORY_EPOCH_TARGETED=1`: a note holds while nothing global moved and no texture it depends on changed. Live in
/// the A/B (diagnostics builds). Off: it holds while nothing at all changed in the list, as before.
pub(crate) fn targeted() -> bool {
    crate::ab::live_flag!("VICTORY_EPOCH_TARGETED")
}

/// Whether the dependencies of a note are worked out whether or not the switch is on (the census of what the
/// targeted rule would keep needs them).
pub(crate) const fn census() -> bool {
    cfg!(feature = "diagnostics")
}

/// The bucket of a texture's key (the address of its host copy).
pub(crate) fn bucket(key: usize) -> usize {
    ((key >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> (usize::BITS - BUCKETS.trailing_zeros())
}

/// The textures a note depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Deps {
    keys: [u16; 2],
    n: u8,
    unscoped: bool,
}

impl Deps {
    /// Depends on no texture (a buffer's view).
    pub(crate) const NONE: Deps = Deps { keys: [0; 2], n: 0, unscoped: false };
    /// Depends on everything the list does.
    pub(crate) const UNSCOPED: Deps = Deps { keys: [0; 2], n: 0, unscoped: true };

    /// Also depends on the texture with key `key`; on everything if that makes more than two.
    pub(crate) fn with(mut self, key: usize) -> Deps {
        let b = bucket(key) as u16;
        if self.keys[..usize::from(self.n)].contains(&b) {
            return self;
        }
        if self.n < 2 {
            self.keys[usize::from(self.n)] = b;
            self.n += 1;
        } else {
            self.unscoped = true;
        }
        self
    }

    fn keys(&self) -> &[u16] {
        &self.keys[..usize::from(self.n)]
    }
}

/// What a note was made under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    all: u64,
    global: u64,
    top: u64,
    deps: Deps,
    /// Made under the targeted rule.
    targeted: bool,
    /// `deps` were worked out (`Deps::UNSCOPED` otherwise).
    known: bool,
}

impl Default for Stamp {
    fn default() -> Stamp {
        Stamp::NEVER
    }
}

impl Stamp {
    /// A note that never holds.
    pub(crate) const NEVER: Stamp = Stamp { all: 0, global: 0, top: 0, deps: Deps::UNSCOPED, targeted: false, known: false };

    /// What the note depends on (everything if it was not worked out).
    pub(crate) fn deps(&self) -> Deps {
        if self.known { self.deps } else { Deps::UNSCOPED }
    }
}

/// The textures a table's notes depend on, the union of its entries'.
#[derive(Clone, Debug, Default)]
pub(crate) struct TableDeps {
    keys: Vec<u16>,
    unscoped: bool,
}

impl TableDeps {
    pub(crate) fn add(&mut self, d: Deps) {
        self.unscoped |= d.unscoped;
        for &k in d.keys() {
            if !self.keys.contains(&k) {
                self.keys.push(k);
            }
        }
    }
}

/// What a table's note was made under (`Stamp` for the union of its entries' textures).
#[derive(Clone, Debug)]
pub(crate) struct TableStamp {
    all: u64,
    global: u64,
    top: u64,
    deps: TableDeps,
    targeted: bool,
    known: bool,
}

impl TableStamp {
    /// A note that never holds.
    pub(crate) const NEVER: TableStamp =
        TableStamp { all: 0, global: 0, top: 0, deps: TableDeps { keys: Vec::new(), unscoped: true }, targeted: false, known: false };
}

/// The clocks of one list.
pub(crate) struct Gens {
    all: AtomicU64,
    global: AtomicU64,
    buckets: Box<[AtomicU64]>,
    last: AtomicU8,
    bumps: [AtomicU64; CAUSES],
    lost: [[AtomicU64; CAUSES]; USES],
    savable: [AtomicU64; USES],
    kept: [AtomicU64; USES],
}

/// Since the last line, of all lists: [`Gens`]' counters.
static LISTS: AtomicU64 = AtomicU64::new(0);
static BUMPS: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
static LOST: [[AtomicU64; CAUSES]; USES] = [const { [const { AtomicU64::new(0) }; CAUSES] }; USES];
static SAVABLE: [AtomicU64; USES] = [const { AtomicU64::new(0) }; USES];
static KEPT: [AtomicU64; USES] = [const { AtomicU64::new(0) }; USES];

impl Gens {
    pub(crate) fn new() -> Gens {
        let start = super::next_epoch();
        Gens {
            all: AtomicU64::new(start),
            global: AtomicU64::new(start),
            buckets: (0..BUCKETS).map(|_| AtomicU64::new(start)).collect(),
            last: AtomicU8::new(0),
            bumps: [const { AtomicU64::new(0) }; CAUSES],
            lost: [const { [const { AtomicU64::new(0) }; CAUSES] }; USES],
            savable: [const { AtomicU64::new(0) }; USES],
            kept: [const { AtomicU64::new(0) }; USES],
        }
    }

    /// The number that moves for every change of any kind (what `HostList::epoch` is).
    pub(crate) fn all(&self) -> u64 {
        self.all.load(Relaxed)
    }

    fn global(&self) -> u64 {
        self.global.load(Relaxed)
    }

    fn note(&self, cause: Cause) {
        if census() {
            self.last.store(cause as u8, Relaxed);
            self.bumps[cause as usize].fetch_add(1, Relaxed);
        }
    }

    /// Something that may touch anything changed.
    pub(crate) fn bump(&self, cause: Cause) {
        let v = super::next_epoch();
        self.all.fetch_max(v, Relaxed);
        self.global.fetch_max(v, Relaxed);
        self.note(cause);
    }

    /// Something that concerns one texture (the address of its host copy) changed.
    pub(crate) fn bump_texture(&self, cause: Cause, key: usize) {
        let v = super::next_epoch();
        self.all.fetch_max(v, Relaxed);
        self.buckets[bucket(key)].fetch_max(v, Relaxed);
        self.note(cause);
    }

    fn top_of(&self, keys: &[u16]) -> u64 {
        keys.iter().map(|&k| self.buckets[usize::from(k)].load(Relaxed)).max().unwrap_or(0)
    }

    /// The stamp of a note made now; `deps` None when they were not worked out (the targeted rule is off and there
    /// is no census).
    pub(crate) fn stamp(&self, deps: Option<Deps>, targeted: bool) -> Stamp {
        let (all, global) = (self.all(), self.global());
        match deps {
            Some(d) => Stamp { all, global, top: self.top_of(d.keys()), deps: d, targeted, known: true },
            None => Stamp { all, global, top: 0, deps: Deps::UNSCOPED, targeted, known: false },
        }
    }

    /// Whether the rule `targeted` is on says the note still holds.
    pub(crate) fn holds(&self, s: &Stamp, targeted: bool) -> bool {
        if s.targeted != targeted {
            return false;
        }
        if !targeted {
            return s.all == self.all();
        }
        self.scoped_holds(s)
    }

    /// The targeted rule over a stamp whose dependencies are known.
    fn scoped_holds(&self, s: &Stamp) -> bool {
        s.known
            && if s.deps.unscoped {
                s.all == self.all()
            } else {
                s.global == self.global() && self.top_of(s.deps.keys()) == s.top
            }
    }

    /// A note about the same record did not hold: counted by the cause of the latest bump; and whether the other rule
    /// would have kept it.
    pub(crate) fn lost(&self, who: Use, s: &Stamp, targeted: bool) {
        if !census() || s.targeted != targeted || s.all == 0 {
            return;
        }
        self.lost[who as usize][usize::from(self.last.load(Relaxed))].fetch_add(1, Relaxed);
        if !targeted && s.known && self.scoped_holds(s) {
            self.savable[who as usize].fetch_add(1, Relaxed);
        }
    }

    /// A note held under the targeted rule: counted when the old rule would have lost it.
    pub(crate) fn kept(&self, who: Use, all: u64) {
        if census() && all != self.all() {
            self.kept[who as usize].fetch_add(1, Relaxed);
        }
    }

    /// The census of the stamp's `all` (for [`Gens::kept`]).
    pub(crate) fn all_of(s: &Stamp) -> u64 {
        s.all
    }

    /// The stamp of a table note made now.
    pub(crate) fn table_stamp(&self, deps: Option<&TableDeps>, targeted: bool) -> TableStamp {
        let (all, global) = (self.all(), self.global());
        match deps {
            Some(d) => TableStamp { all, global, top: self.top_of(&d.keys), deps: d.clone(), targeted, known: true },
            None => TableStamp { all, global, top: 0, deps: TableDeps { keys: Vec::new(), unscoped: true }, targeted, known: false },
        }
    }

    pub(crate) fn table_holds(&self, s: &TableStamp, targeted: bool) -> bool {
        if s.targeted != targeted {
            return false;
        }
        if !targeted {
            return s.all == self.all();
        }
        self.table_scoped_holds(s)
    }

    fn table_scoped_holds(&self, s: &TableStamp) -> bool {
        s.known
            && if s.deps.unscoped {
                s.all == self.all()
            } else {
                s.global == self.global() && self.top_of(&s.deps.keys) == s.top
            }
    }

    /// The table stamp `s`, which holds now, also covers `more` from now on (and what it covered is as it was).
    pub(crate) fn table_extend(&self, s: &mut TableStamp, more: &TableDeps) {
        if !s.known {
            return;
        }
        let mut union = std::mem::take(&mut s.deps);
        union.unscoped |= more.unscoped;
        for &k in &more.keys {
            if !union.keys.contains(&k) {
                union.keys.push(k);
            }
        }
        *s = self.table_stamp(Some(&union), s.targeted);
    }

    /// As [`Gens::lost`] for a table's note.
    pub(crate) fn table_lost(&self, s: &TableStamp, targeted: bool) {
        if !census() || s.targeted != targeted || s.all == 0 {
            return;
        }
        self.lost[Use::Table as usize][usize::from(self.last.load(Relaxed))].fetch_add(1, Relaxed);
        if !targeted && s.known && self.table_scoped_holds(s) {
            self.savable[Use::Table as usize].fetch_add(1, Relaxed);
        }
    }

    /// A table's note held: counted when the old rule would have lost it.
    pub(crate) fn table_kept(&self, s: &TableStamp) {
        if census() && s.all != self.all() {
            self.kept[Use::Table as usize].fetch_add(1, Relaxed);
        }
    }

    /// The list begins again (or is dropped): its counts go to the frame's (only the ones that are not 0: a list is reset
    /// hundreds of times a frame).
    pub(crate) fn flush(&self) {
        if !census() {
            return;
        }
        fn add<'a>(to: impl Iterator<Item = &'a AtomicU64>, from: impl Iterator<Item = &'a AtomicU64>) {
            for (to, from) in to.zip(from) {
                let n = from.swap(0, Relaxed);
                if n > 0 {
                    to.fetch_add(n, Relaxed);
                }
            }
        }
        LISTS.fetch_add(1, Relaxed);
        add(BUMPS.iter(), self.bumps.iter());
        add(LOST.iter().flatten(), self.lost.iter().flatten());
        add(SAVABLE.iter(), self.savable.iter());
        add(KEPT.iter(), self.kept.iter());
    }
}

impl Drop for Gens {
    fn drop(&mut self) {
        self.flush();
    }
}

/// With the frame line: what moved the lists' epochs per frame, and what that cost the notes.
pub(crate) fn line(frames: f64) {
    let lists = LISTS.swap(0, Relaxed) as f64;
    let bumps: Vec<f64> = BUMPS.iter().map(|b| b.swap(0, Relaxed) as f64).collect();
    let lost: Vec<Vec<f64>> = LOST.iter().map(|u| u.iter().map(|c| c.swap(0, Relaxed) as f64).collect()).collect();
    let savable: Vec<f64> = SAVABLE.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let kept: Vec<f64> = KEPT.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let total: f64 = bumps.iter().sum();
    if total == 0.0 || frames <= 0.0 {
        return;
    }
    let by_cause = |v: &[f64]| {
        let mut s = String::new();
        for (i, n) in v.iter().enumerate().filter(|(_, n)| **n > 0.0) {
            use std::fmt::Write;
            let _ = write!(s, "{} {:.0}, ", NAMES[i], n / frames);
        }
        s
    };
    let mut lost_text = String::new();
    for (i, u) in lost.iter().enumerate() {
        let sum: f64 = u.iter().sum();
        use std::fmt::Write;
        let _ = write!(
            lost_text,
            "{}: {:.0} lost ({}), {:.0} the targeted rule would have kept, {:.0} kept by it; ",
            USE_NAMES[i],
            sum / frames,
            by_cause(u.as_slice()).trim_end_matches(", "),
            savable[i] / frames,
            kept[i] / frames
        );
    }
    tracing::info!(
        "list epoch per frame (VICTORY_EPOCH_TARGETED): {:.1} lists, {:.0} bumps ({:.1} a list: {}); notes of the same record lost to an epoch (by the cause of the latest bump): {}",
        lists / frames,
        total / frames,
        total / lists.max(1.0),
        by_cause(bumps.as_slice()).trim_end_matches(", "),
        lost_text.trim_end_matches("; "),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny generator (xorshift), no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Keys with a bucket each of their own.
    fn distinct_keys(n: usize) -> Vec<usize> {
        let mut keys: Vec<usize> = Vec::new();
        let mut at = 0x1_0000usize;
        while keys.len() < n {
            at += 0x230;
            if keys.iter().all(|&k| bucket(k) != bucket(at)) {
                keys.push(at);
            }
        }
        keys
    }

    /// The exact model: what a stamp made at step `then` depends on, and every event since.
    #[derive(Clone)]
    enum Dep {
        Keys(Vec<usize>),
        Everything,
    }

    #[derive(Clone, Copy)]
    enum Event {
        Global,
        Texture(usize),
    }

    fn deps_of(d: &Dep) -> Deps {
        match d {
            Dep::Everything => Deps::UNSCOPED,
            Dep::Keys(keys) => keys.iter().fold(Deps::NONE, |d, &k| d.with(k)),
        }
    }

    /// Whether any event since `then` touches what the note depends on, under the targeted rule.
    fn changed(events: &[Event], then: usize, dep: &Dep) -> bool {
        events[then..].iter().any(|e| match (e, dep) {
            (_, Dep::Everything) => true,
            (Event::Global, _) => true,
            (Event::Texture(k), Dep::Keys(keys)) => keys.contains(k),
        })
    }

    fn random_dep(rng: &mut Rng, keys: &[usize]) -> Dep {
        match rng.below(6) {
            0 => Dep::Everything,
            1 => Dep::Keys(Vec::new()),
            2 => Dep::Keys(vec![keys[rng.below(keys.len() as u64) as usize]]),
            _ => {
                let a = keys[rng.below(keys.len() as u64) as usize];
                let b = keys[rng.below(keys.len() as u64) as usize];
                Dep::Keys(if a == b { vec![a] } else { vec![a, b] })
            }
        }
    }

    /// No note survives a change it depends on, and none dies of one it does not (the keys have buckets of their
    /// own), over random sequences of stamps and changes.
    #[test]
    fn a_note_holds_exactly_while_nothing_it_depends_on_changed() {
        let keys = distinct_keys(24);
        for seed in 1..=40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let g = Gens::new();
            let mut events: Vec<Event> = Vec::new();
            let mut notes: Vec<(usize, Dep, Stamp, Stamp)> = Vec::new();
            for _ in 0..200 {
                match rng.below(5) {
                    0 => {
                        g.bump(Cause::Defer);
                        events.push(Event::Global);
                    }
                    1 | 2 => {
                        let k = keys[rng.below(keys.len() as u64) as usize];
                        g.bump_texture(Cause::TextureState, k);
                        events.push(Event::Texture(k));
                    }
                    _ => {
                        let dep = random_dep(&mut rng, &keys);
                        let targeted = g.stamp(Some(deps_of(&dep)), true);
                        let plain = g.stamp(Some(deps_of(&dep)), false);
                        notes.push((events.len(), dep, targeted, plain));
                    }
                }
                for (then, dep, targeted, plain) in &notes {
                    let moved = changed(&events, *then, dep);
                    assert_eq!(g.holds(targeted, true), !moved, "seed {seed}: targeted rule, {} events since", events.len() - then);
                    let any = events.len() > *then;
                    assert_eq!(g.holds(plain, false), !any, "seed {seed}: the old rule holds only while nothing changed");
                    // A note made under one rule never holds under the other.
                    assert!(!g.holds(targeted, false) && !g.holds(plain, true));
                }
            }
        }
    }

    /// With keys that may share buckets a note can be lost too early, never kept too long.
    #[test]
    fn a_shared_bucket_only_ends_notes_early() {
        let keys: Vec<usize> = (0..3000).map(|i| 0x40_0000 + i * 0x40).collect();
        let mut rng = Rng(0xDEAD_BEEF_1234_5679);
        let g = Gens::new();
        let mut events: Vec<Event> = Vec::new();
        let mut notes: Vec<(usize, Dep, Stamp)> = Vec::new();
        let mut early = 0;
        for _ in 0..600 {
            match rng.below(4) {
                0 => {
                    let k = keys[rng.below(keys.len() as u64) as usize];
                    g.bump_texture(Cause::TextureFirstUse, k);
                    events.push(Event::Texture(k));
                }
                1 => {
                    g.bump(Cause::PlaceCopy);
                    events.push(Event::Global);
                }
                _ => {
                    let dep = random_dep(&mut rng, &keys);
                    notes.push((events.len(), dep.clone(), g.stamp(Some(deps_of(&dep)), true)));
                }
            }
            for (then, dep, s) in &notes {
                let moved = changed(&events, *then, dep);
                if g.holds(s, true) {
                    assert!(!moved, "a note outlived a change it depends on");
                } else if !moved {
                    early += 1;
                }
            }
        }
        // (Notes ended early are the price of 1,024 buckets; the rule only has to never keep one too long.)
        let _ = early;
    }

    #[test]
    fn a_textures_first_use_ends_only_the_notes_that_depend_on_it() {
        let [a, b, c] = [0x10_0000usize, 0x10_0230, 0x10_0460];
        assert!(bucket(a) != bucket(b) && bucket(b) != bucket(c) && bucket(a) != bucket(c));
        let g = Gens::new();
        let of_a = g.stamp(Some(Deps::NONE.with(a)), true);
        let of_ab = g.stamp(Some(Deps::NONE.with(a).with(b)), true);
        let buffer = g.stamp(Some(Deps::NONE), true);
        let anything = g.stamp(Some(Deps::UNSCOPED), true);
        g.bump_texture(Cause::TextureFirstUse, c);
        assert!(g.holds(&of_a, true) && g.holds(&of_ab, true) && g.holds(&buffer, true), "c is nobody's but its own");
        assert!(!g.holds(&anything, true), "a note that depends on everything ends");
        g.bump_texture(Cause::TextureState, b);
        assert!(g.holds(&of_a, true) && !g.holds(&of_ab, true) && g.holds(&buffer, true));
        g.bump(Cause::CopyDeferred);
        assert!(!g.holds(&of_a, true) && !g.holds(&buffer, true), "a global change ends them all");
        assert!(!g.holds(&Stamp::NEVER, true) && !g.holds(&Stamp::NEVER, false));
    }

    #[test]
    fn more_than_two_textures_depend_on_everything_and_notes_of_another_list_never_hold() {
        let d = Deps::NONE.with(0x1000).with(0x2230).with(0x4460);
        assert!(d.unscoped, "a third texture makes it depend on everything");
        assert_eq!(Deps::NONE.with(0x1000).with(0x1000), Deps::NONE.with(0x1000));
        let (a, b) = (Gens::new(), Gens::new());
        let s = a.stamp(Some(Deps::NONE), true);
        assert!(a.holds(&s, true) && !b.holds(&s, true));
        let s = a.stamp(Some(Deps::NONE), false);
        assert!(a.holds(&s, false) && !b.holds(&s, false));
        // Without the dependencies worked out the targeted rule keeps nothing.
        let unknown = a.stamp(None, true);
        assert!(!a.holds(&unknown, true));
        assert_eq!(unknown.deps(), Deps::UNSCOPED);
    }

    #[test]
    fn a_tables_note_holds_while_none_of_its_textures_changed_and_grows_with_its_readers() {
        let keys = distinct_keys(8);
        let g = Gens::new();
        let mut first = TableDeps::default();
        first.add(Deps::NONE.with(keys[0]).with(keys[1]));
        first.add(Deps::NONE);
        let mut stamp = g.table_stamp(Some(&first), true);
        g.bump_texture(Cause::TextureFirstUse, keys[5]);
        assert!(g.table_holds(&stamp, true), "a texture the table does not hold");
        // Another reader of the same table also depends on keys[2]: the note covers it from now on.
        let mut second = TableDeps::default();
        second.add(Deps::NONE.with(keys[2]));
        g.table_extend(&mut stamp, &second);
        assert!(g.table_holds(&stamp, true));
        g.bump_texture(Cause::TextureState, keys[2]);
        assert!(!g.table_holds(&stamp, true), "a texture of the second reader");
        let mut stamp = g.table_stamp(Some(&first), true);
        g.bump_texture(Cause::TextureState, keys[1]);
        assert!(!g.table_holds(&stamp, true));
        stamp = g.table_stamp(Some(&first), true);
        g.bump(Cause::Defer);
        assert!(!g.table_holds(&stamp, true));
        // One entry that depends on everything: the table does too.
        let mut open = TableDeps::default();
        open.add(Deps::UNSCOPED);
        let stamp = g.table_stamp(Some(&open), true);
        g.bump_texture(Cause::Settle, keys[7]);
        assert!(!g.table_holds(&stamp, true));
        // The old rule: any change.
        let stamp = g.table_stamp(None, false);
        assert!(g.table_holds(&stamp, false));
        g.bump_texture(Cause::Settle, keys[7]);
        assert!(!g.table_holds(&stamp, false));
        assert!(!g.table_holds(&TableStamp::NEVER, true) && !g.table_holds(&TableStamp::NEVER, false));
    }

    /// Notes of one table over random changes: for each reader that made it ready, the note never holds past a
    /// change of a texture it read (or a global one) since the reader did.
    #[test]
    fn a_table_note_never_outlives_a_change_of_any_texture_a_reader_read() {
        let keys = distinct_keys(16);
        for seed in 1..=40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
            let g = Gens::new();
            let mut events: Vec<Event> = Vec::new();
            let mut stamp = g.table_stamp(Some(&TableDeps::default()), true);
            // (when it finished, what it read) of the readers the note is for.
            let mut readers: Vec<(usize, Vec<usize>)> = Vec::new();
            for _ in 0..200 {
                match rng.below(4) {
                    0 => {
                        g.bump(Cause::Reset);
                        events.push(Event::Global);
                    }
                    1 => {
                        let k = keys[rng.below(keys.len() as u64) as usize];
                        g.bump_texture(Cause::TextureState, k);
                        events.push(Event::Texture(k));
                    }
                    _ => {
                        // A reader finishes: the table's note is made new if it lapsed, else grows.
                        let a = keys[rng.below(keys.len() as u64) as usize];
                        let b = keys[rng.below(keys.len() as u64) as usize];
                        let mut d = TableDeps::default();
                        d.add(Deps::NONE.with(a).with(b));
                        if g.table_holds(&stamp, true) {
                            g.table_extend(&mut stamp, &d);
                        } else {
                            stamp = g.table_stamp(Some(&d), true);
                            readers.clear();
                        }
                        readers.push((events.len(), vec![a, b]));
                    }
                }
                if g.table_holds(&stamp, true) {
                    for (since, read) in &readers {
                        let touched = events[*since..].iter().any(|e| match e {
                            Event::Global => true,
                            Event::Texture(k) => read.contains(k),
                        });
                        assert!(!touched, "seed {seed}: a table note held past a change of what a reader read");
                    }
                }
            }
        }
    }

    #[test]
    fn the_census_counts_bumps_by_cause_and_what_the_other_rule_would_keep() {
        let g = Gens::new();
        let s = g.stamp(Some(Deps::NONE.with(0x9000)), false);
        g.bump_texture(Cause::TextureFirstUse, 0x1_2340);
        g.bump_texture(Cause::TextureFirstUse, 0x1_5670);
        assert!(!g.holds(&s, false));
        g.lost(Use::Entry, &s, false);
        if census() {
            assert_eq!(g.lost[Use::Entry as usize][Cause::TextureFirstUse as usize].load(Relaxed), 1);
            assert_eq!(g.savable[Use::Entry as usize].load(Relaxed), 1, "the targeted rule keeps it");
        }
        g.bump(Cause::Defer);
        if census() {
            assert_eq!(g.bumps[Cause::TextureFirstUse as usize].load(Relaxed), 2);
            assert_eq!(g.bumps[Cause::Defer as usize].load(Relaxed), 1);
        }
        assert_eq!(NAMES.len(), CAUSES);
        assert!(bucket(usize::MAX) < BUCKETS && bucket(0) < BUCKETS && bucket(0x7ffe_1234_5670) < BUCKETS);
    }
}

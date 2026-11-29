//! What keeps a host resource alive while descriptor slots show it, with no COM reference, no lock and no retire for
//! each slot (`VICTORY_LIST_LIFETIMES=1`, read once: process pairs, not the A/B).
//!
//! # The old way, and what it costs
//!
//! Shaders index the view heaps directly, so a slot the title has not rewritten since it released a resource may still
//! be read, and a freed host resource read there is a page fault on the card. Every dynamic slot therefore held a COM
//! reference of its resource (`HostHeap::kept`): a lock per slot, an `AddRef` on a count all the translating threads
//! fight over, and, when the slot was given another resource, a push of the old one on the retire queue. The list
//! threads paid 11 ms of CPU a frame for it (LIST2, IND3; and the title's mirror waited on the same locks, HLE1).
//!
//! # The invariant
//!
//! **I: a resource that a slot of any heap shows is alive, and stays alive until every submission that was recorded or
//! begun before the slot stopped showing it has finished.**
//!
//! The old way kept I by the slot's own reference (alive while shown) and by the retire queue (a resource let go at
//! submission number N is dropped when N, plus the bury lag, has finished). This keeps it by two things that are not
//! per slot:
//!
//! * a slot is one word, the address of what it shows ([`Shown`], written with one atomic swap);
//! * the process holds **one** reference for each distinct resource shown in any slot (the registry of [`Core`]), taken
//!   when the resource is first shown, and a sweep lets it go (to the retire queue, stamped with the submission number
//!   of that moment) when a scan of every slot finds nothing that shows it.
//!
//! A resource let go by the sweep is stamped after the slot stopped showing it, so its stamp is never lower than the old
//! way's, and it waits for the same submissions and the same lag: nothing is freed earlier than before, some things a
//! sweep's interval later (250 ms).
//!
//! # The race, and why it is closed
//!
//! The sweep scans while threads write. A thread that shows R registers it, stores R in the slot, and the sweep may
//! have scanned that slot before the store. So the sweep first bumps an epoch (`SeqCst`), and the thread, after its
//! store (`SeqCst` swap), reads the epoch (`SeqCst`) again: if it moved, the thread registers R again at the new epoch,
//! and a registered resource whose epoch is the sweep's own is not let go by it. If it did not move, the sweep begins
//! after the store and its scan sees it. (A store buffer pattern: in the one total order of the `SeqCst` operations
//! either the scan reads the store or the thread reads the bump.) A thread keeps a table of the resources it registered
//! in the epoch it saw, emptied when the epoch moves, so the registry's lock is taken once for each resource and thread
//! in an epoch, and a slot that shows its resource already is one relaxed load.
//!
//! The caller of [`Core::show`] holds a reference of the resource for the call, so a resource let go by a sweep in the
//! window between the thread's registering and its second look is alive for the thread to register again.
//!
//! # Validation (`VICTORY_LIST_LIFETIMES=2`, and always in debug builds)
//!
//! A resource the sweep lets go is not handed to the retire queue at once: it waits in the limbo, still held, until the
//! submissions numbered up to its stamp have finished (the fence). Every sweep (and the last look at that fence) checks
//! that no slot shows a limbo resource that the registry does not hold again; a slot that does is a descriptor pointing
//! at a resource that may be freed ("poisoned": the next use of it is a bug), and it is counted and logged as an error
//! (a debug build panics). It has to be seen by `confirm` sweeps in a row, so a thread that is slow between its store
//! and its second look is not taken for a bug.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::sparse::{PAGE, zeroed_u64};
use crate::host::AddressHash;

type Hash = BuildHasherDefault<AddressHash>;

/// Registry shards (a lock each).
const SHARDS: usize = 16;
/// Slots of a thread's table of the resources it registered in the epoch it saw (a power of two).
const CACHE: usize = 4096;

/// The address of the resource each slot of a heap shows (0: none), in pages made when a slot in one is first written:
/// a word a slot, not a lock and a pointer.
pub(crate) struct Shown {
    pages: Box<[OnceLock<Box<[AtomicU64]>>]>,
    len: usize,
}

impl Shown {
    fn new(len: usize) -> Shown {
        let pages: Vec<OnceLock<Box<[AtomicU64]>>> =
            (0..len.div_ceil(PAGE)).map(|_| OnceLock::new()).collect();
        Shown {
            pages: pages.into_boxed_slice(),
            len,
        }
    }

    /// Slot `index`, its page made if it is not.
    fn get(&self, index: usize) -> Option<&AtomicU64> {
        if index >= self.len {
            return None;
        }
        let page = self.pages[index / PAGE].get_or_init(|| zeroed_u64(PAGE).into_boxed_slice());
        Some(&page[index % PAGE])
    }

    /// Slot `index` if its page was made.
    fn peek(&self, index: usize) -> Option<&AtomicU64> {
        if index >= self.len {
            return None;
        }
        Some(&self.pages.get(index / PAGE)?.get()?[index % PAGE])
    }

    /// What slot `index` shows (0: nothing).
    pub(crate) fn raw(&self, index: usize) -> usize {
        self.peek(index).map_or(0, |w| w.load(SeqCst) as usize)
    }

    /// Slot `index` shows nothing. (No resource is taken hold of: whatever it showed stays held until a sweep finds it
    /// shown nowhere.)
    pub(crate) fn clear(&self, index: usize) {
        if let Some(word) = self.peek(index)
            && word.load(Relaxed) != 0
        {
            word.store(0, Relaxed);
        }
    }

    /// Calls `each` with every address that is shown in a slot, in slot order, one call for each slot that shows one.
    fn scan(&self, mut each: impl FnMut(usize)) {
        for page in self.pages.iter() {
            let Some(page) = page.get() else { continue };
            for word in page.iter() {
                let v = word.load(SeqCst);
                if v != 0 {
                    each(v as usize);
                }
            }
        }
    }

    /// Writes slot `index` behind the registry's back (tests of the validation).
    #[cfg(test)]
    fn poke(&self, index: usize, raw: usize) {
        if let Some(word) = self.get(index) {
            word.store(raw as u64, SeqCst);
        }
    }
}

/// A resource the registry holds: one reference however many slots show it, and the last epoch it was registered in.
struct Pin<T> {
    held: T,
    seen: u64,
}

/// A resource the sweep let go of, held until its stamp has finished (validation).
struct Limbo<T> {
    raw: usize,
    held: T,
    stamp: u64,
    /// In how many sweeps in a row a slot showed it.
    shown: u32,
}

/// What one sweep did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sweep {
    /// Distinct resources the scan found shown.
    pub(crate) found: usize,
    /// Held by the registry after the sweep.
    pub(crate) pinned: usize,
    /// Let go by it.
    pub(crate) released: usize,
    /// Waiting in the limbo (validation).
    pub(crate) limbo: usize,
    /// Descriptors that point at a resource that was let go, seen by this sweep.
    pub(crate) violations: usize,
}

struct Sweeper<T> {
    found: HashSet<usize, Hash>,
    limbo: Vec<Limbo<T>>,
}

/// The registry of the resources shown in slots, and what lets them go.
///
/// `T` is the resource's reference (`ID3D12Resource`; a test's own type).
pub(crate) struct Core<T: Clone + Send + 'static> {
    id: u64,
    /// Bumped by each sweep before it scans.
    epoch: AtomicU64,
    shards: Box<[Mutex<HashMap<usize, Pin<T>, Hash>>]>,
    /// The arrays of slots of every heap alive.
    arrays: Mutex<Vec<Weak<Shown>>>,
    sweeper: Mutex<Sweeper<T>>,
    /// Lets go of a reference: to the retire queue.
    release: Box<dyn Fn(T) + Send + Sync>,
    /// The number a resource let go now is stamped with, and the number of the newest submission finished.
    clock: Box<dyn Fn() -> (u64, u64) + Send + Sync>,
    /// Sweeps in a row that must see a slot show a limbo resource to count it (0: no validation).
    confirm: u32,
    /// Panics on a violation (debug builds).
    strict: bool,
    totals: [AtomicU64; 3],
}

static CORES: AtomicU64 = AtomicU64::new(1);

impl<T: Clone + Send + 'static> Core<T> {
    pub(crate) fn new(
        release: impl Fn(T) + Send + Sync + 'static,
        clock: impl Fn() -> (u64, u64) + Send + Sync + 'static,
    ) -> Core<T> {
        let shards: Vec<Mutex<HashMap<usize, Pin<T>, Hash>>> = (0..SHARDS)
            .map(|_| Mutex::new(HashMap::default()))
            .collect();
        Core {
            id: CORES.fetch_add(1, Relaxed),
            epoch: AtomicU64::new(1),
            shards: shards.into_boxed_slice(),
            arrays: Mutex::new(Vec::new()),
            sweeper: Mutex::new(Sweeper {
                found: HashSet::default(),
                limbo: Vec::new(),
            }),
            release: Box::new(release),
            clock: Box::new(clock),
            confirm: 0,
            strict: false,
            totals: [const { AtomicU64::new(0) }; 3],
        }
    }

    /// With validation: a slot must show a let go resource in `confirm` sweeps in a row to be a violation; `strict`
    /// panics on one.
    pub(crate) fn validating(mut self, confirm: u32, strict: bool) -> Core<T> {
        self.confirm = confirm;
        self.strict = strict;
        self
    }

    /// The slots of a heap of `len`, scanned by every sweep while they live.
    pub(crate) fn new_shown(&self, len: usize) -> Arc<Shown> {
        let shown = Arc::new(Shown::new(len));
        self.arrays
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(&shown));
        shown
    }

    fn shard(&self, raw: usize) -> &Mutex<HashMap<usize, Pin<T>, Hash>> {
        &self.shards[mix(raw) % SHARDS]
    }

    /// Slot `index` of `shown` shows `held`, whose address is `raw`. The caller holds `held` for the call.
    pub(crate) fn show(&self, shown: &Shown, index: usize, raw: usize, held: &T) {
        debug_assert!(raw != 0);
        let Some(slot) = shown.get(index) else { return };
        // The same again: it was registered when it was put there, and it is found by every scan since.
        if slot.load(Relaxed) == raw as u64 {
            return;
        }
        let epoch = self.epoch.load(SeqCst);
        if !self.known(raw, epoch) {
            self.register(raw, held, epoch);
            self.learn(raw, epoch);
        }
        #[cfg(test)]
        hook("registered");
        slot.swap(raw as u64, SeqCst);
        #[cfg(test)]
        hook("stored");
        let now = self.epoch.load(SeqCst);
        if now != epoch {
            // A sweep began since the epoch was read: it may have scanned this slot before the store.
            self.register(raw, held, now);
            self.learn(raw, now);
        }
    }

    /// Holds `held` (at `raw`) for the sweeps of `epoch`, one reference however many slots show it.
    fn register(&self, raw: usize, held: &T, epoch: u64) {
        let mut shard = self.shard(raw).lock().unwrap_or_else(|e| e.into_inner());
        match shard.entry(raw) {
            std::collections::hash_map::Entry::Occupied(mut at) => {
                let pin = at.get_mut();
                if pin.seen < epoch {
                    pin.seen = epoch;
                }
            }
            std::collections::hash_map::Entry::Vacant(at) => {
                at.insert(Pin {
                    held: held.clone(),
                    seen: epoch,
                });
            }
        }
    }

    /// Whether this thread registered `raw` in `epoch`.
    fn known(&self, raw: usize, epoch: u64) -> bool {
        CACHE_OF
            .try_with(|c| {
                let mut c = c.borrow_mut();
                c.sync(self.id, epoch);
                c.lines[mix(raw) & (CACHE - 1)] == raw
            })
            .unwrap_or(false)
    }

    fn learn(&self, raw: usize, epoch: u64) {
        let _ = CACHE_OF.try_with(|c| {
            let mut c = c.borrow_mut();
            c.sync(self.id, epoch);
            c.lines[mix(raw) & (CACHE - 1)] = raw;
        });
    }

    /// What is held for `raw`, a reference of it (diagnostics, tests).
    pub(crate) fn pinned(&self, raw: usize) -> Option<T> {
        self.shard(raw)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&raw)
            .map(|p| p.held.clone())
    }

    /// How many resources the registry holds (tests).
    #[cfg(test)]
    pub(crate) fn pinned_count(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    /// Violations seen so far (validation tests).
    #[cfg(test)]
    pub(crate) fn violations(&self) -> u64 {
        self.totals[2].load(Relaxed)
    }

    /// Sweeps made, resources let go (to the retire queue), violations seen.
    pub(crate) fn totals(&self) -> (u64, u64, u64) {
        (
            self.totals[0].load(Relaxed),
            self.totals[1].load(Relaxed),
            self.totals[2].load(Relaxed),
        )
    }

    /// Lets go of what no slot shows. One at a time; may be called from any thread.
    pub(crate) fn sweep(&self) -> Sweep {
        let mut guard = self.sweeper.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        // (Before anything is read: a store after this is seen by its writer's second look at the epoch.)
        let epoch = self.epoch.fetch_add(1, SeqCst) + 1;
        state.found.clear();
        let arrays: Vec<Arc<Shown>> = {
            let mut list = self.arrays.lock().unwrap_or_else(|e| e.into_inner());
            list.retain(|w| w.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        {
            let found = &mut state.found;
            for shown in &arrays {
                let mut last = 0usize;
                shown.scan(|v| {
                    if v != last {
                        found.insert(v);
                        last = v;
                    }
                });
            }
        }
        // What was registered before this epoch and is shown nowhere.
        let mut let_go: Vec<(usize, T)> = Vec::new();
        let mut pinned = 0usize;
        for shard in self.shards.iter() {
            let mut map = shard.lock().unwrap_or_else(|e| e.into_inner());
            let dead: Vec<usize> = map
                .iter()
                .filter(|(raw, pin)| pin.seen < epoch && !state.found.contains(*raw))
                .map(|(raw, _)| *raw)
                .collect();
            for raw in dead {
                if let Some(pin) = map.remove(&raw) {
                    let_go.push((raw, pin.held));
                }
            }
            pinned += map.len();
        }
        let mut result = Sweep {
            found: state.found.len(),
            pinned,
            released: let_go.len(),
            limbo: 0,
            violations: 0,
        };
        if self.confirm == 0 {
            // (Let go with no lock held.)
            for (_, held) in let_go {
                (self.release)(held);
            }
        } else {
            let (stamp, finished) = (self.clock)();
            for (raw, held) in let_go {
                state.limbo.push(Limbo {
                    raw,
                    held,
                    stamp,
                    shown: 0,
                });
            }
            let mut at = 0;
            while at < state.limbo.len() {
                let item = &mut state.limbo[at];
                let shows = state.found.contains(&item.raw)
                    && !self
                        .shard(item.raw)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&item.raw);
                item.shown = if shows { item.shown + 1 } else { 0 };
                let wrong = item.shown >= self.confirm;
                if wrong {
                    result.violations += 1;
                    tracing::error!(
                        resource = %format!("{:#x}", item.raw),
                        "list lifetimes: a descriptor slot shows a host resource whose hold was let go (it may be freed while the card reads it)"
                    );
                }
                if wrong || finished >= item.stamp {
                    // (The fence it waited for has passed, and the last look found no slot pointing at it.)
                    let item = state.limbo.swap_remove(at);
                    (self.release)(item.held);
                } else {
                    at += 1;
                }
            }
            result.limbo = state.limbo.len();
        }
        self.totals[0].fetch_add(1, Relaxed);
        self.totals[1].fetch_add(result.released as u64, Relaxed);
        self.totals[2].fetch_add(result.violations as u64, Relaxed);
        if result.violations > 0 && self.strict {
            drop(guard);
            panic!(
                "list lifetimes: {} descriptor slots show host resources that were let go",
                result.violations
            );
        }
        result
    }
}

/// A spread of an address (pointers are aligned and close).
fn mix(raw: usize) -> usize {
    ((raw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize
}

/// A thread's table of what it registered in an epoch.
struct Cache {
    core: u64,
    epoch: u64,
    lines: Vec<usize>,
}

impl Cache {
    /// Emptied when the epoch or the core is another than the table's.
    fn sync(&mut self, core: u64, epoch: u64) {
        if self.core != core || self.epoch != epoch || self.lines.len() != CACHE {
            self.lines.clear();
            self.lines.resize(CACHE, 0);
            self.core = core;
            self.epoch = epoch;
        }
    }
}

thread_local! {
    static CACHE_OF: RefCell<Cache> = const { RefCell::new(Cache { core: 0, epoch: 0, lines: Vec::new() }) };
}

#[cfg(test)]
type Hook = Box<dyn FnMut(&'static str)>;

#[cfg(test)]
thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// A test's own code at the points of [`Core::show`] that matter for the race (on this thread).
#[cfg(test)]
fn hook(at: &'static str) {
    let taken = HOOK.with(|h| h.borrow_mut().take());
    if let Some(mut f) = taken {
        f(at);
        HOOK.with(|h| *h.borrow_mut() = Some(f));
    }
}

// ---- The process's own: `ID3D12Resource`s, retired by the host, swept by a thread of ours. ----

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces the switch for the heaps this thread makes next (tests).
#[cfg(test)]
pub(crate) fn force_enabled(on: Option<bool>) {
    TEST_ON.with(|t| t.set(on));
}

/// What `VICTORY_LIST_LIFETIMES` says: 0 off (the default), 1 on, 2 on with validation.
fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        match std::env::var("VICTORY_LIST_LIFETIMES")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    })
}

/// Whether the heaps made now keep their resources by [`Core`] (read once; a heap keeps the way it was made in).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    level() != 0
}

/// The registry of the process.
pub(crate) fn registry() -> &'static Core<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    static CORE: OnceLock<Core<ID3D12Resource>> = OnceLock::new();
    static SWEEPER: std::sync::Once = std::sync::Once::new();
    let core = CORE.get_or_init(|| {
        let core = Core::new(crate::host::retire_resource, || {
            let (started, finished) = crate::host::submissions();
            // (What the title made and the host has not begun gets the next numbers, as for any retired object.)
            (started + crate::queue::queued(), finished)
        });
        if cfg!(debug_assertions) || level() >= 2 {
            core.validating(2, cfg!(debug_assertions))
        } else {
            core
        }
    });
    if level() != 0 {
        SWEEPER.call_once(|| {
            tracing::info!(
                validating = (cfg!(debug_assertions) || level() >= 2),
                "list lifetimes on (VICTORY_LIST_LIFETIMES): descriptor slots hold no COM reference; the process holds one for each resource shown"
            );
            let _ = std::thread::Builder::new().name("victory-lifetimes".into()).spawn(move || {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
                // SAFETY: this thread's own.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                let every = std::time::Duration::from_millis(
                    std::env::var("VICTORY_LIFETIMES_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(250).max(10),
                );
                let mut said = std::time::Instant::now();
                loop {
                    std::thread::sleep(every);
                    let swept = core.sweep();
                    if said.elapsed() >= std::time::Duration::from_secs(5) {
                        said = std::time::Instant::now();
                        let (sweeps, released, violations) = core.totals();
                        tracing::info!(
                            pinned = swept.pinned,
                            shown = swept.found,
                            limbo = swept.limbo,
                            sweeps,
                            released,
                            violations,
                            "list lifetimes (VICTORY_LIST_LIFETIMES): resources held for the slots that show them"
                        );
                    }
                }
            });
        });
    }
    core
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    /// A resource of a test: its number is its address (never reused, so a use after free is seen), and it says when it
    /// is dropped.
    struct Res {
        id: usize,
        world: Arc<World>,
    }

    impl Drop for Res {
        fn drop(&mut self) {
            self.world.alive[self.id].store(false, SeqCst);
        }
    }

    type H = Arc<Res>;

    /// The card's side of a test: the numbers of submissions, the line of what is let go, and which resources live.
    struct World {
        started: AtomicU64,
        finished: AtomicU64,
        lag: u64,
        line: Mutex<VecDeque<(u64, H)>>,
        alive: Box<[AtomicBool]>,
        next: AtomicUsize,
    }

    impl World {
        fn new(lag: u64, most: usize) -> Arc<World> {
            Arc::new(World {
                started: AtomicU64::new(0),
                finished: AtomicU64::new(0),
                lag,
                line: Mutex::new(VecDeque::new()),
                alive: (0..most).map(|_| AtomicBool::new(false)).collect(),
                next: AtomicUsize::new(1),
            })
        }

        fn make(self: &Arc<Self>) -> H {
            let id = self.next.fetch_add(1, SeqCst);
            self.alive[id].store(true, SeqCst);
            Arc::new(Res {
                id,
                world: self.clone(),
            })
        }

        fn is_alive(&self, id: usize) -> bool {
            self.alive[id].load(SeqCst)
        }

        /// What the host's retire queue does: let go at the numbers the stamp says (stamp, plus the lag, finished).
        fn bury(&self) {
            let finished = self.finished.load(SeqCst);
            let mut gone = Vec::new();
            {
                let mut line = self.line.lock().unwrap();
                let mut i = 0;
                while i < line.len() {
                    if line[i].0 + self.lag <= finished {
                        gone.extend(line.remove(i));
                    } else {
                        i += 1;
                    }
                }
            }
            drop(gone);
        }

        fn submit(&self) -> u64 {
            self.started.fetch_add(1, SeqCst) + 1
        }

        fn finish(&self, number: u64) {
            self.finished.fetch_max(number, SeqCst);
            self.bury();
        }
    }

    fn core_of(world: &Arc<World>) -> Core<H> {
        let (a, b) = (world.clone(), world.clone());
        Core::new(
            move |h: H| {
                a.line
                    .lock()
                    .unwrap()
                    .push_back((a.started.load(SeqCst), h))
            },
            move || (b.started.load(SeqCst), b.finished.load(SeqCst)),
        )
    }

    #[test]
    fn a_resource_the_title_freed_stays_while_a_slot_shows_it_and_waits_for_the_card_after() {
        let world = World::new(0, 64);
        let core = core_of(&world);
        let shown = core.new_shown(100);
        let r = world.make();
        let id = r.id;
        core.show(&shown, 3, id, &r);
        core.show(&shown, 9, id, &r);
        assert_eq!(core.pinned_count(), 1, "one hold for two slots");
        // The title frees it.
        drop(r);
        for _ in 0..5 {
            core.sweep();
            world.finish(world.submit());
        }
        assert!(world.is_alive(id), "shown by two slots: held");
        // One slot lets go, the other still shows it.
        shown.clear(3);
        core.sweep();
        assert!(world.is_alive(id));
        // The last one is given another resource.
        let other = world.make();
        core.show(&shown, 9, other.id, &other);
        // A list that began before the slot let go of it is on the card.
        let flying = world.submit();
        let swept = core.sweep();
        assert_eq!(swept.released, 1);
        assert!(core.pinned(id).is_none());
        assert!(
            world.is_alive(id),
            "a submission that may read it has not finished"
        );
        world.bury();
        assert!(world.is_alive(id));
        world.finish(flying);
        assert!(
            !world.is_alive(id),
            "freed once that submission has finished"
        );
        assert!(world.is_alive(other.id));
    }

    #[test]
    fn what_is_let_go_waits_the_lag_like_the_retire_queue() {
        let world = World::new(2, 64);
        let core = core_of(&world);
        let shown = core.new_shown(10);
        let r = world.make();
        let id = r.id;
        core.show(&shown, 1, id, &r);
        drop(r);
        shown.clear(1);
        let stamp = world.submit();
        core.sweep();
        world.finish(stamp);
        assert!(world.is_alive(id), "the lag has not passed");
        world.finish(world.submit());
        assert!(world.is_alive(id));
        world.finish(world.submit());
        assert!(!world.is_alive(id));
    }

    #[test]
    fn a_slot_shown_again_takes_no_hold_and_a_sweep_keeps_a_resource_that_a_slot_shows() {
        let world = World::new(0, 64);
        let core = core_of(&world);
        let shown = core.new_shown(8192);
        let r = world.make();
        for slot in [0usize, 1, 5000, 8000, 5000, 1] {
            core.show(&shown, slot, r.id, &r);
        }
        // Registered once: the table's own count and the caller's.
        assert_eq!(Arc::strong_count(&r), 2);
        for _ in 0..3 {
            let swept = core.sweep();
            assert_eq!((swept.released, swept.found), (0, 1));
        }
        // After the sweeps the thread registers again in the new epoch, and the count is the same.
        core.show(&shown, 7, r.id, &r);
        assert_eq!(Arc::strong_count(&r), 2);
        assert_eq!(shown.raw(5000), r.id);
        assert_eq!(shown.raw(4999), 0);
        assert_eq!(shown.raw(9000), 0);
    }

    /// The sweep that comes between a thread's registering and its store: it scans the slot before the store, finds
    /// nothing, and lets the resource go; the thread's second look at the epoch registers it again.
    #[test]
    fn a_sweep_between_the_registering_and_the_store_does_not_leave_the_slot_unheld() {
        let world = World::new(0, 64);
        let core = Arc::new(core_of(&world));
        let shown = core.new_shown(16);
        let r = world.make();
        let id = r.id;
        let (c, swept) = (core.clone(), Arc::new(Mutex::new(None)));
        let seen = swept.clone();
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |at: &'static str| {
                if at == "registered" {
                    *seen.lock().unwrap() = Some(c.sweep());
                }
            }))
        });
        core.show(&shown, 4, id, &r);
        HOOK.with(|h| *h.borrow_mut() = None);
        let swept = swept.lock().unwrap().take().expect("the sweep ran");
        assert_eq!(
            swept.released, 1,
            "it did let the resource go: no slot showed it yet"
        );
        drop(r);
        world.finish(world.submit());
        assert!(
            world.is_alive(id),
            "but the slot shows it, so it is held again"
        );
        assert!(core.pinned(id).is_some());
        // And nothing is let go by the sweeps after.
        for _ in 0..3 {
            assert_eq!(core.sweep().released, 0);
        }
        assert!(world.is_alive(id));
    }

    /// The sweep that comes between the store and the second look finds the slot.
    #[test]
    fn a_sweep_between_the_store_and_the_second_look_finds_the_slot() {
        let world = World::new(0, 64);
        let core = Arc::new(core_of(&world));
        let shown = core.new_shown(16);
        let r = world.make();
        let id = r.id;
        let c = core.clone();
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |at: &'static str| {
                if at == "stored" {
                    assert_eq!(c.sweep().released, 0);
                }
            }))
        });
        core.show(&shown, 4, id, &r);
        HOOK.with(|h| *h.borrow_mut() = None);
        drop(r);
        world.finish(world.submit());
        assert!(world.is_alive(id));
        assert_eq!(core.sweep().released, 0);
    }

    #[test]
    fn heaps_that_are_gone_let_go_what_only_they_showed() {
        let world = World::new(0, 64);
        let core = core_of(&world);
        let shown = core.new_shown(16);
        let r = world.make();
        let id = r.id;
        core.show(&shown, 2, id, &r);
        drop(r);
        drop(shown);
        assert_eq!(core.sweep().released, 1);
        world.finish(world.submit());
        assert!(!world.is_alive(id));
    }

    #[test]
    fn a_slot_that_shows_a_resource_the_registry_let_go_is_a_violation_after_confirm_sweeps() {
        let world = World::new(0, 64);
        let core = core_of(&world).validating(2, false);
        let shown = core.new_shown(16);
        let r = world.make();
        let id = r.id;
        core.show(&shown, 2, id, &r);
        drop(r);
        shown.clear(2);
        // A submission that may have read it is on the card.
        world.submit();
        let swept = core.sweep();
        assert_eq!(
            (swept.released, swept.limbo),
            (1, 1),
            "held in the limbo until its fence passes"
        );
        assert!(world.is_alive(id));
        // A descriptor written behind the registry's back, as a bug would.
        shown.poke(6, id);
        assert_eq!(core.sweep().violations, 0, "seen once");
        let swept = core.sweep();
        assert_eq!(swept.violations, 1, "seen twice in a row");
        assert_eq!(core.violations(), 1);
        assert_eq!(swept.limbo, 0);
        // A resource shown again the right way is no violation (it is held again).
        let again = world.make();
        core.show(&shown, 1, again.id, &again);
        shown.clear(1);
        core.sweep();
        core.show(&shown, 1, again.id, &again);
        for _ in 0..4 {
            assert_eq!(core.sweep().violations, 0);
        }
    }

    #[test]
    fn the_limbo_lets_go_at_the_fence_and_finds_no_violation_in_a_clean_run() {
        let world = World::new(0, 256);
        let core = core_of(&world).validating(2, false);
        let shown = core.new_shown(64);
        for round in 0..20usize {
            let r = world.make();
            core.show(&shown, round % 64, r.id, &r);
            core.show(&shown, (round + 1) % 64, r.id, &r);
            drop(r);
            let n = world.submit();
            core.sweep();
            world.finish(n);
        }
        for slot in 0..64 {
            shown.clear(slot);
        }
        for _ in 0..3 {
            core.sweep();
            world.finish(world.submit());
        }
        assert_eq!(core.violations(), 0);
        assert_eq!(core.pinned_count(), 0);
        assert!(
            (1..21).all(|id| !world.is_alive(id)),
            "everything is freed in the end"
        );
    }

    /// Threads show, overwrite, clear and free (the title) while lists are on the card and sweeps run: nothing a list may
    /// read through a slot is freed before the list has finished, nothing is left held after, and a validating core
    /// sees no descriptor pointing at a resource it let go.
    #[test]
    fn stress_nothing_is_freed_while_a_list_in_flight_may_read_it() {
        for (lag, validate) in [(0u64, false), (2, false), (0, true), (3, true)] {
            stress(lag, validate);
        }
    }

    fn stress(lag: u64, validate: bool) {
        const SLOTS: usize = 96;
        const OWNERS: usize = 48;
        const WRITERS: usize = 4;
        const ROUNDS: usize = 25_000;
        let world = World::new(lag, WRITERS * ROUNDS + 4096);
        let mut core = core_of(&world);
        if validate {
            // (A thread that is slow between its store and its second look is not a bug: many sweeps in a row.)
            core = core.validating(400, false);
        }
        let core = Arc::new(core);
        let shown = core.new_shown(SLOTS);
        let owners: Mutex<Vec<Option<H>>> = Mutex::new(vec![None; OWNERS]);
        let writing = AtomicUsize::new(WRITERS);
        let bad = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..WRITERS {
                let (world, core, shown, owners, writing) =
                    (&world, &core, &shown, &owners, &writing);
                s.spawn(move || {
                    let mut x = 0x2545_F491_4F6C_DD1Du64 ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9);
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    for _ in 0..ROUNDS {
                        let slot = (next() % SLOTS as u64) as usize;
                        let which = (next() % OWNERS as u64) as usize;
                        match next() % 10 {
                            // The title makes a resource, shows it and frees the one it had.
                            0..=2 => {
                                let r = world.make();
                                core.show(shown, slot, r.id, &r);
                                let old = owners.lock().unwrap()[which].replace(r);
                                drop(old);
                            }
                            // The title frees one.
                            3 => {
                                let old = owners.lock().unwrap()[which].take();
                                drop(old);
                            }
                            // Another slot shows one that is made.
                            4..=7 => {
                                let r = owners.lock().unwrap()[which].clone();
                                if let Some(r) = r {
                                    core.show(shown, slot, r.id, &r);
                                }
                            }
                            // A slot shows nothing.
                            _ => shown.clear(slot),
                        }
                    }
                    writing.fetch_sub(1, SeqCst);
                });
            }
            // The sweeps.
            s.spawn(|| {
                while writing.load(SeqCst) > 0 {
                    core.sweep();
                    std::thread::yield_now();
                }
            });
            // The card: lists that begin, read what the slots show at some point, and finish later.
            s.spawn(|| {
                let mut flying: VecDeque<(u64, Vec<usize>)> = VecDeque::new();
                let check = |reads: &[usize], at: &str| {
                    for &id in reads {
                        if !world.is_alive(id) {
                            bad.fetch_add(1, SeqCst);
                            eprintln!("a resource shown by a slot when a list was on the card was freed ({at}): {id}");
                        }
                    }
                };
                while writing.load(SeqCst) > 0 {
                    let number = world.submit();
                    // The list reads the slots as they are while it runs.
                    let reads: Vec<usize> = (0..SLOTS).map(|i| shown.raw(i)).filter(|&r| r != 0).collect();
                    check(&reads, "at its start");
                    flying.push_back((number, reads));
                    if flying.len() > 3 {
                        let (number, reads) = flying.pop_front().unwrap();
                        check(&reads, "when it finished");
                        world.finish(number);
                    }
                    std::thread::yield_now();
                }
                while let Some((number, reads)) = flying.pop_front() {
                    check(&reads, "when it finished, at the end");
                    world.finish(number);
                }
            });
        });
        assert_eq!(bad.load(SeqCst), 0, "lag {lag}, validating {validate}");
        assert_eq!(core.violations(), 0, "lag {lag}");
        // The end: nothing shows anything and the title has freed all.
        for slot in 0..SLOTS {
            shown.clear(slot);
        }
        owners
            .lock()
            .unwrap()
            .iter_mut()
            .for_each(|o| drop(o.take()));
        for _ in 0..4 {
            core.sweep();
            for _ in 0..=lag + 1 {
                world.finish(world.submit());
            }
        }
        assert_eq!(
            core.pinned_count(),
            0,
            "lag {lag}: the registry holds nothing"
        );
        let live = (1..world.next.load(SeqCst))
            .filter(|&id| world.is_alive(id))
            .count();
        assert_eq!(live, 0, "lag {lag}: every resource was freed in the end");
    }

    /// A thread's table of what it registered is good for one epoch only: a sweep may have let go of any of it.
    #[test]
    fn the_threads_table_is_emptied_when_the_epoch_moves() {
        let world = World::new(0, 16);
        let core = core_of(&world);
        let shown = core.new_shown(16);
        let r = world.make();
        core.show(&shown, 1, r.id, &r);
        let epoch = core.epoch.load(SeqCst);
        assert!(core.known(r.id, epoch));
        core.sweep();
        assert!(
            !core.known(r.id, core.epoch.load(SeqCst)),
            "registered again in the new epoch before it counts"
        );
    }
}

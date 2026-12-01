//! COWN2, stage 1 of option C (the GPU-owned pages): the ownership ledger with its fault-pull protocol, and the byte
//! oracle that audits it (`VICTORY_COWN=1`, a measurement, off by default).
//!
//! Option C leaves what shaders wrote on the card: title memory over it is trapped, and the first access of any thread
//! faults, pulls the bytes from the card, and goes on. `land/owed.rs` is a lazy landing built on `PAGE_GUARD` that
//! still fetches the bytes before it traps (it saves the merge, not the fetch), and `pagetrap.rs` is the hard trap with
//! the landing left eager. What neither has is the protocol itself as a thing that can be tested: who may pull, what the
//! others do meanwhile, what a GPU write does to a page that is being pulled, what happens when the thread that pulls
//! does not come back. This file is that protocol, with nothing of the process in it:
//!
//! - [`Ledger`] is the table of ownership, one entry per unit (a key: the stage-2 build keys it by 64 KiB block, the
//!   shadow below by the 4 KiB page `pagetrap` traps). A unit with no entry is `Clean` (title memory is the truth),
//!   `Owned` is "the card holds the truth and the pages are trapped", `Pulling` is "one thread is bringing the bytes".
//!   Every change of the trap (arm, release) is made INSIDE the ledger's lock, together with the change of state, so
//!   that a trap never exists without an entry (a thread that faults on a page whose entry is gone finds it `Clean`
//!   and its access goes on: the page was released by the one that pulled).
//! - [`Table`] is the ledger with the two things the process has to give it ([`Pages`]: what the card holds, how to put
//!   it into title memory and release the pages, how to arm). Its [`Table::access`] is what the handler calls; its
//!   [`Table::gpu_wrote`] is what the landing calls when the card completes a flight that wrote a unit.
//! - The rules, each tested in this file against a fake card and fake pages:
//!   1. the first thread to fault on an `Owned` unit pulls; every other thread that touches it waits for that pull and
//!      then goes on (a hard trap, not `PAGE_GUARD`: the second thread must not pass while the first is still merging;
//!      the test `a_guard_that_the_first_access_consumes_lets_a_second_reader_see_old_bytes` shows the hole that a
//!      one-shot trap has and `a_second_reader_waits_for_the_pull` shows it closed);
//!   2. the fetch runs outside the lock; the merge and the release run inside it, after a check that the thread still
//!      holds the pull (its epoch), so that a thread that was taken over after [`Table::patience`] writes nothing;
//!   3. a GPU write announced while a pull is in progress waits for the pull to end (the merge of the older bytes must
//!      not come after the landing of the newer ones) and then arms again (`Owned` after `Pulling`);
//!   4. a GPU write to an `Owned` unit only raises the generation: the card is still the truth, the trap stands;
//!   5. a write of the title's to an owned unit pulls first, as a read does, so a write can never reach a stale unit.
//!   The invariant the tests check on a byte model is **I1**: a read that starts after the title has seen the fence of
//!   flight g (the fence is set after [`Table::gpu_wrote`] returned: arm-before-fence) returns the bytes of flight g or
//!   of a later one, never older.
//! - [`diff`] and the scratch store are the byte oracle: a copy of what a landing put on a page, taken just before the
//!   page is trapped, against what the page holds at the first access, dword by dword (`pagetrap` keeps sixteen sums of
//!   256 bytes: it says that a line differs, not which bytes, and it cannot tell a rewritten dword from a moved one).
//!   Nothing can write a trapped page through the trap, so any difference is a writer the trap does not see (an alias
//!   view of the same memory, a kernel write that was not told): the first ones are logged with the page, the offset
//!   and the bytes on both sides.
//!
//! `VICTORY_COWN=1` (the audit, the landing stays EAGER): `pagetrap`'s shadow runs (as with `VICTORY_GPUPAGES=shadow`),
//! keeps a full copy of each page it traps, and at the title's first access (and when a sample ends with no access)
//! compares the page with the copy; and it drives a shadow [`Ledger`] with the order of events the real handler
//! produces (landing = own, first access = pull begin, release = pull end, end of a sample = retire), counting every
//! event the protocol does not allow (`illegal`, must be 0). The fetch is not made in the shadow: the oracle's "card
//! side" is what the landing delivered (stage 2 fetches from the card at the fault and compares that).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

/// The page the shadow traps and audits.
const PAGE: usize = 4096;
/// Pages the scratch store holds at most (16 MB): over it, a page is trapped as before and not audited.
const SCRATCH_MAX: usize = 4096;
/// Mismatches logged in full.
const LOGGED: u64 = 8;

/// `VICTORY_COWN`: 0 off (default), 1 the audit with the landing eager. Read once.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("VICTORY_COWN")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// Whether the audit is asked for.
pub(crate) fn on() -> bool {
    mode() >= 1
}

#[cfg(test)]
static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For the tests of `pagetrap`: the audit on or off whatever the environment says.
#[cfg(test)]
pub(crate) fn force(on: bool) {
    FORCED.store(on, Ordering::SeqCst);
}

/// Whether the hooks of the shadow do anything.
fn audit_on() -> bool {
    #[cfg(test)]
    {
        if FORCED.load(Ordering::Relaxed) {
            return true;
        }
    }
    on()
}

// ---------------------------------------------------------------------------------------------------------------
// The ledger.
// ---------------------------------------------------------------------------------------------------------------

/// What a unit is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum State {
    /// Title memory is the truth (no entry).
    Clean,
    /// The card holds the truth; the title's pages are trapped.
    Owned,
    /// One thread is bringing the bytes; the others wait.
    Pulling,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    state: State,
    /// The newest flight that wrote the unit, as announced by the landing.
    flight: u64,
    /// Which pull holds the unit: a thread that takes over a pull that took too long makes a new one.
    epoch: u64,
}

/// What [`Ledger::own`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Own {
    /// The unit was clean and is owned now (the trap was armed).
    Owned,
    /// It was owned already: the card is still the truth, the trap stands, the generation went up.
    Replaced,
    /// A pull went on too long to wait for: the caller lands this flight as before (eager) and counts it.
    Stuck,
}

/// What [`Ledger::begin`] says to a thread that touched a unit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Begin {
    /// Not owned (any more): the access goes on.
    Clean,
    /// This thread pulls: the epoch that holds the unit, and the generation to bring.
    Pull { epoch: u64, flight: u64 },
    /// Another thread pulls: wait for the end of that epoch.
    Wait { epoch: u64 },
}

/// How a pull ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum End {
    Done,
    /// The thread was taken over: its bytes were not merged.
    Lost,
}

/// What [`Table::access`] did for the thread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    /// Nothing was owed.
    Clean,
    /// This thread pulled.
    Pulled,
    /// Another thread pulled and this one waited.
    Waited,
}

/// The counters of a ledger.
pub(crate) mod stat {
    pub(crate) const OWNED: usize = 0;
    pub(crate) const REPLACED: usize = 1;
    pub(crate) const PULLS: usize = 2;
    pub(crate) const WAITS: usize = 3;
    pub(crate) const TAKEOVERS: usize = 4;
    pub(crate) const LOST: usize = 5;
    pub(crate) const RETIRED: usize = 6;
    pub(crate) const ILLEGAL: usize = 7;
    pub(crate) const OWN_WAITS: usize = 8;
    pub(crate) const STUCK: usize = 9;
    pub(crate) const N: usize = 10;
}

/// The table of ownership.
pub(crate) struct Ledger {
    map: Mutex<HashMap<u64, Entry>>,
    changed: Condvar,
    stats: [AtomicU64; stat::N],
}

impl Default for Ledger {
    fn default() -> Ledger {
        Ledger::new()
    }
}

impl Ledger {
    pub(crate) fn new() -> Ledger {
        Ledger {
            map: Mutex::new(HashMap::new()),
            changed: Condvar::new(),
            stats: [const { AtomicU64::new(0) }; stat::N],
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<u64, Entry>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn bump(&self, i: usize) {
        self.stats[i].fetch_add(1, Ordering::Relaxed);
    }

    /// A counter of [`stat`].
    pub(crate) fn count(&self, i: usize) -> u64 {
        self.stats[i].load(Ordering::Relaxed)
    }

    /// What `key` is now.
    pub(crate) fn state(&self, key: u64) -> State {
        self.lock().get(&key).map_or(State::Clean, |e| e.state)
    }

    /// The units that are not clean.
    pub(crate) fn owed(&self) -> Vec<u64> {
        let mut keys: Vec<u64> = self.lock().keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    /// The card has completed flight `flight`, which wrote the unit. A clean unit becomes owned and `arm` (the trap) runs
    /// inside the lock, so that no thread can pull between the entry and the trap and leave the trap with no entry. An
    /// owned unit only takes the newer generation. A unit being pulled is waited for (up to `patience`): the merge of
    /// the bytes a pull brings must not come after the landing of newer ones, and a trap armed over a pull in progress
    /// would be released by it.
    pub(crate) fn own(&self, key: u64, flight: u64, patience: Duration, arm: impl FnOnce()) -> Own {
        let mut arm = Some(arm);
        let mut map = self.lock();
        loop {
            match map.get(&key).map(|e| e.state) {
                None | Some(State::Clean) => {
                    map.insert(
                        key,
                        Entry {
                            state: State::Owned,
                            flight,
                            epoch: 0,
                        },
                    );
                    if let Some(arm) = arm.take() {
                        arm();
                    }
                    self.bump(stat::OWNED);
                    return Own::Owned;
                }
                Some(State::Owned) => {
                    if let Some(e) = map.get_mut(&key) {
                        e.flight = e.flight.max(flight);
                    }
                    self.bump(stat::REPLACED);
                    return Own::Replaced;
                }
                Some(State::Pulling) => {
                    self.bump(stat::OWN_WAITS);
                    let (m, timed) = self
                        .changed
                        .wait_timeout(map, patience)
                        .unwrap_or_else(|e| e.into_inner());
                    map = m;
                    if timed.timed_out() && map.get(&key).is_some_and(|e| e.state == State::Pulling)
                    {
                        self.bump(stat::STUCK);
                        return Own::Stuck;
                    }
                }
            }
        }
    }

    /// A thread touched the unit.
    pub(crate) fn begin(&self, key: u64) -> Begin {
        let mut map = self.lock();
        match map.get_mut(&key) {
            None => Begin::Clean,
            Some(e) => match e.state {
                State::Clean => Begin::Clean,
                State::Owned => {
                    e.state = State::Pulling;
                    e.epoch += 1;
                    self.bump(stat::PULLS);
                    Begin::Pull {
                        epoch: e.epoch,
                        flight: e.flight,
                    }
                }
                State::Pulling => Begin::Wait { epoch: e.epoch },
            },
        }
    }

    /// Waits for the end of the pull `epoch` of `key`, at most `patience`. Whether it ended.
    pub(crate) fn wait(&self, key: u64, epoch: u64, patience: Duration) -> bool {
        let map = self.lock();
        self.bump(stat::WAITS);
        let (_map, timed) = self
            .changed
            .wait_timeout_while(map, patience, |m| {
                m.get(&key)
                    .is_some_and(|e| e.state == State::Pulling && e.epoch == epoch)
            })
            .unwrap_or_else(|e| e.into_inner());
        !timed.timed_out()
    }

    /// The thread that waited the whole patience takes the pull over, if it is still the one it waited for.
    pub(crate) fn takeover(&self, key: u64, epoch: u64) -> Option<(u64, u64)> {
        let mut map = self.lock();
        match map.get_mut(&key) {
            Some(e) if e.state == State::Pulling && e.epoch == epoch => {
                e.epoch += 1;
                self.bump(stat::TAKEOVERS);
                Some((e.epoch, e.flight))
            }
            _ => None,
        }
    }

    /// The pull `epoch` has its bytes: `land` (merge into title memory, release the pages) runs inside the lock if the
    /// thread still holds the pull, and the unit is clean. A thread that was taken over merges nothing.
    pub(crate) fn end(&self, key: u64, epoch: u64, land: impl FnOnce()) -> End {
        let mut map = self.lock();
        let holds = map
            .get(&key)
            .is_some_and(|e| e.state == State::Pulling && e.epoch == epoch);
        if holds {
            land();
            map.remove(&key);
            self.changed.notify_all();
            End::Done
        } else {
            self.bump(stat::LOST);
            End::Lost
        }
    }

    /// An owned unit is given up with no pull (the eager landing of the same bytes, the end of a sample): `undo`
    /// takes the trap off inside the lock. A unit that is not owned is an event the protocol does not allow.
    pub(crate) fn retire(&self, key: u64, undo: impl FnOnce()) -> bool {
        let mut map = self.lock();
        match map.get(&key).map(|e| e.state) {
            Some(State::Owned) => {
                undo();
                map.remove(&key);
                self.changed.notify_all();
                self.bump(stat::RETIRED);
                true
            }
            _ => {
                self.bump(stat::ILLEGAL);
                false
            }
        }
    }

    /// The end of a pull whose epoch the caller does not carry (the shadow: the handler's claim is unique).
    pub(crate) fn finish(&self, key: u64) -> bool {
        let mut map = self.lock();
        match map.get(&key).map(|e| e.state) {
            Some(State::Pulling) => {
                map.remove(&key);
                self.changed.notify_all();
                true
            }
            _ => {
                self.bump(stat::ILLEGAL);
                false
            }
        }
    }

    /// A pull the protocol did not expect to find (`begin` of the shadow gave something else).
    pub(crate) fn illegal(&self) {
        self.bump(stat::ILLEGAL);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The table: the ledger and the pages.
// ---------------------------------------------------------------------------------------------------------------

/// What the card brings for a unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fetched {
    /// The newest flight the bytes hold.
    pub(crate) flight: u64,
    /// The dwords that differ from what title memory holds: offset in dwords, value.
    pub(crate) words: Vec<(usize, u32)>,
}

/// What the process gives the table. In the game: the card's copy and the fetch (`relay_card_back`'s round trip), the
/// merge under the title's newer writes (`land::piece`), `VirtualProtect`. In the tests: a fake card and fake pages.
pub(crate) trait Pages: Sync {
    /// What the card holds for `key`, newer than what title memory holds, as of flight `flight` or later. Runs outside the
    /// ledger's lock and may take as long as a round trip. It must return a state of the unit after some flight, never
    /// a mix of two (the real fetch waits for the flights that declare the unit: rule R-TEAR of PAGES1).
    fn fetch(&self, key: u64, flight: u64) -> Fetched;
    /// Merges `got` into title memory and releases the pages, so that when it returns a thread that touches them goes
    /// on. Runs inside the ledger's lock.
    fn land(&self, key: u64, got: &Fetched);
    /// Traps the pages. Runs inside the ledger's lock.
    fn trap(&self, key: u64);
}

/// The ledger and the pages.
pub(crate) struct Table<P: Pages> {
    pub(crate) ledger: Ledger,
    pub(crate) pages: P,
    /// How long a thread waits for another's pull before it takes it over.
    pub(crate) patience: Duration,
}

impl<P: Pages> Table<P> {
    pub(crate) fn new(pages: P, patience: Duration) -> Table<P> {
        Table {
            ledger: Ledger::new(),
            pages,
            patience,
        }
    }

    /// The landing: the card completed flight `flight`, which wrote `key`. Must return before the title's fence for that
    /// flight is set (arm-before-fence).
    pub(crate) fn gpu_wrote(&self, key: u64, flight: u64) -> Own {
        self.ledger
            .own(key, flight, self.patience, || self.pages.trap(key))
    }

    /// An access of any thread to the pages of `key` (what the handler calls). When it returns the pages are readable
    /// and writable unless the unit was armed again meanwhile, in which case the access faults again.
    pub(crate) fn access(&self, key: u64) -> Access {
        let mut waited = false;
        loop {
            match self.ledger.begin(key) {
                Begin::Clean => {
                    return if waited {
                        Access::Waited
                    } else {
                        Access::Clean
                    };
                }
                Begin::Pull { epoch, flight } => {
                    self.pull(key, epoch, flight);
                    return Access::Pulled;
                }
                Begin::Wait { epoch } => {
                    waited = true;
                    if !self.ledger.wait(key, epoch, self.patience)
                        && let Some((epoch, flight)) = self.ledger.takeover(key, epoch)
                    {
                        self.pull(key, epoch, flight);
                        return Access::Pulled;
                    }
                }
            }
        }
    }

    fn pull(&self, key: u64, epoch: u64, flight: u64) {
        let got = self.pages.fetch(key, flight);
        self.ledger.end(key, epoch, || self.pages.land(key, &got));
    }

    /// Lands everything owed (the panic button, the kernel hooks of stage 2, the end of a test).
    pub(crate) fn finish_all(&self) {
        for key in self.ledger.owed() {
            self.access(key);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The byte oracle.
// ---------------------------------------------------------------------------------------------------------------

/// How two byte strings differ, in dwords.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Diff {
    /// Dwords that differ.
    pub(crate) dwords: u32,
    /// Byte offset of the first and of the last.
    pub(crate) first: u32,
    pub(crate) last: u32,
}

/// Compares `expected` with `actual` dword by dword (over the shorter, a multiple of 4 bytes).
pub(crate) fn diff(expected: &[u8], actual: &[u8]) -> Diff {
    let mut out = Diff::default();
    for (i, (a, b)) in expected
        .chunks_exact(4)
        .zip(actual.chunks_exact(4))
        .enumerate()
    {
        if a != b {
            if out.dwords == 0 {
                out.first = (i * 4) as u32;
            }
            out.last = (i * 4) as u32;
            out.dwords += 1;
        }
    }
    out
}

/// The copies of the pages the shadow traps, as the landing wrote them.
struct Scratch {
    map: HashMap<usize, Box<[u8; PAGE]>>,
    free: Vec<Box<[u8; PAGE]>>,
}

fn scratch() -> MutexGuard<'static, Scratch> {
    static SCRATCH: OnceLock<Mutex<Scratch>> = OnceLock::new();
    SCRATCH
        .get_or_init(|| {
            Mutex::new(Scratch {
                map: HashMap::new(),
                free: Vec::new(),
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Reads a page of title memory into `into`, eight bytes at a time (the page may be written meanwhile: what is read is
/// what the audit compares).
///
/// # Safety
/// `page` is a readable page of this process.
unsafe fn copy_page(page: usize, into: &mut [u8; PAGE]) {
    for i in 0..PAGE / 8 {
        // SAFETY: the caller's.
        let w = unsafe { ((page + i * 8) as *const u64).read_volatile() };
        into[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
    }
}

/// The counters of the audit.
mod audit {
    use std::sync::atomic::AtomicU64;

    pub(super) const AUDITED: usize = 0;
    pub(super) const DIFFERS: usize = 1;
    pub(super) const DWORDS: usize = 2;
    pub(super) const AUDITED_END: usize = 3;
    pub(super) const DIFFERS_END: usize = 4;
    pub(super) const UNAUDITED: usize = 5;
    pub(super) const FULL: usize = 6;
    pub(super) const N: usize = 7;
    pub(super) static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
}

fn add(i: usize) {
    audit::COUNTS[i].fetch_add(1, Ordering::Relaxed);
}

fn shadow() -> &'static Ledger {
    static SHADOW: OnceLock<Ledger> = OnceLock::new();
    SHADOW.get_or_init(Ledger::new)
}

#[cfg(test)]
static VERDICTS: Mutex<Vec<(usize, bool, Diff)>> = Mutex::new(Vec::new());

/// The verdicts the audit has given for `page`, in order: whether the compare was at the title's first access, and
/// what differed.
#[cfg(test)]
pub(crate) fn verdicts_of(page: usize) -> Vec<(bool, Diff)> {
    VERDICTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|v| v.0 == page)
        .map(|v| (v.1, v.2))
        .collect()
}

/// What the shadow ledger says of `page`.
#[cfg(test)]
pub(crate) fn state_of(page: usize) -> State {
    shadow().state(page as u64)
}

/// A landing wrote `page` and the shadow is about to trap it (the page is readable, the sums are taken): the copy of
/// what the landing put, and the page is owned.
pub(crate) fn on_arm(page: usize) {
    if !audit_on() {
        return;
    }
    {
        let mut s = scratch();
        if s.map.len() >= SCRATCH_MAX && !s.map.contains_key(&page) {
            add(audit::FULL);
        } else {
            let mut b = s.free.pop().unwrap_or_else(|| Box::new([0u8; PAGE]));
            // SAFETY: the shadow's own page, committed read-write (`armable`), not yet trapped.
            unsafe { copy_page(page, &mut b) };
            if let Some(old) = s.map.insert(page, b) {
                s.free.push(old);
            }
        }
    }
    shadow().own(
        page as u64,
        crate::frame::current(),
        Duration::from_millis(1),
        || {},
    );
}

/// The page could not be trapped after all: given up.
pub(crate) fn on_unarmed(page: usize) {
    if !audit_on() {
        return;
    }
    shadow().retire(page as u64, || {});
    drop_copy(page);
}

fn drop_copy(page: usize) {
    let mut s = scratch();
    if let Some(b) = s.map.remove(&page) {
        s.free.push(b);
    }
}

/// A thread's access claimed the trap on `page`: the pull begins (the one claim the handler lets through).
pub(crate) fn on_pull_begin(page: usize) {
    if !audit_on() {
        return;
    }
    match shadow().begin(page as u64) {
        Begin::Pull { .. } => {}
        _ => shadow().illegal(),
    }
}

/// The handler (`fault`) or the end of a sample (`resolve_armed`) has made `page` readable and not writable, so that
/// nothing can change it while it is compared with what the landing wrote. `fault`: at the title's first access.
pub(crate) fn on_verify(page: usize, fault: bool) {
    if !audit_on() {
        return;
    }
    let mut now = [0u8; PAGE];
    let d = {
        let s = scratch();
        let Some(saved) = s.map.get(&page) else {
            add(audit::UNAUDITED);
            return;
        };
        // SAFETY: made readable by the caller, whose trap holds writers off.
        unsafe { copy_page(page, &mut now) };
        diff(&saved[..], &now[..])
    };
    add(if fault {
        audit::AUDITED
    } else {
        audit::AUDITED_END
    });
    #[cfg(test)]
    {
        VERDICTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((page, fault, d));
    }
    if d.dwords == 0 {
        return;
    }
    add(if fault {
        audit::DIFFERS
    } else {
        audit::DIFFERS_END
    });
    audit::COUNTS[audit::DWORDS].fetch_add(u64::from(d.dwords), Ordering::Relaxed);
    let n = audit::COUNTS[audit::DIFFERS].load(Ordering::Relaxed)
        + audit::COUNTS[audit::DIFFERS_END].load(Ordering::Relaxed);
    if n <= LOGGED {
        let at = d.first as usize;
        let n = 8.min(PAGE - at);
        let s = scratch();
        let saved = s.map.get(&page).map_or([0u8; 8], |b| {
            let mut a = [0u8; 8];
            a[..n].copy_from_slice(&b[at..at + n]);
            a
        });
        tracing::warn!(
            "COWN audit: a trapped page is not as the landing wrote it: page {page:#x} ({}), {} dwords differ, first at +{:#x} (landed {:02x?}, now {:02x?}), last at +{:#x}: something wrote it that does not go through the trap (an alias view, a kernel write that was not told)",
            if fault {
                "at the title's first access"
            } else {
                "at the end of a sample"
            },
            d.dwords,
            d.first,
            saved,
            &now[at..at + n],
            d.last,
        );
    }
}

/// The access that claimed `page` is over: the page is released, the pull ends.
pub(crate) fn on_pull_end(page: usize) {
    if !audit_on() {
        return;
    }
    shadow().finish(page as u64);
    drop_copy(page);
}

/// A sample ended with no access: the trap is off, the unit goes back to clean.
pub(crate) fn on_retire(page: usize) {
    if !audit_on() {
        return;
    }
    shadow().retire(page as u64, || {});
    drop_copy(page);
}

/// A line for the 5 s report (totals since the start).
pub(crate) fn log() {
    if !audit_on() {
        return;
    }
    let a = |i: usize| audit::COUNTS[i].load(Ordering::Relaxed);
    let l = shadow();
    tracing::info!(
        "cown audit (VICTORY_COWN={}, the landing stays eager; totals): {} pages compared byte for byte at the title's first access, {} differ ({} dwords in all, the first {} logged); {} compared at the end of a sample with no access, {} differ; {} not compared (no copy), {} not trapped for want of room for a copy (cap {}); shadow ledger: {} owned, {} pulls begun, {} retired with no pull, {} owned now, {} events the protocol does not allow (must be 0)",
        mode(),
        a(audit::AUDITED),
        a(audit::DIFFERS),
        a(audit::DWORDS),
        LOGGED,
        a(audit::AUDITED_END),
        a(audit::DIFFERS_END),
        a(audit::UNAUDITED),
        a(audit::FULL),
        SCRATCH_MAX,
        l.count(stat::OWNED),
        l.count(stat::PULLS),
        l.count(stat::RETIRED),
        l.owed().len(),
        l.count(stat::ILLEGAL),
    );
    let differs = a(audit::DIFFERS) + a(audit::DIFFERS_END);
    if differs > 0 || l.count(stat::ILLEGAL) > 0 {
        tracing::warn!(
            "COWN audit: {differs} trapped pages differed from what the landing wrote and the shadow ledger saw {} impossible events: option C's premise (title memory over a landed page is what the card delivered until the first access) does not hold for these pages; read the first ones logged above before going on",
            l.count(stat::ILLEGAL)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    /// Dwords per unit: the card writes the first half, the title the second.
    const D: usize = 64;
    const CARD: usize = 32;

    /// A fake card and fake pages of `units` units. The card's state is a log of the writes of each flight, applied
    /// atomically; title memory is atomics; the trap is a flag, and the model's access ([`Fake::read`], [`Fake::write`])
    /// does what the hardware does: faults into the table while the flag is set.
    struct Fake {
        /// The card: per unit, the dwords of the flights, in order (flight, dword, value).
        card: Mutex<Vec<Vec<(u64, usize, u32)>>>,
        /// Title memory.
        mem: Vec<Vec<AtomicU32>>,
        /// The newest flight merged into title memory, per unit.
        delivered: Vec<AtomicU64>,
        trapped: Vec<AtomicBool>,
        merges: AtomicUsize,
        /// Held by a test inside the fetch, to make a pull take as long as it wants.
        gate: Mutex<Option<Arc<Barrier>>>,
        /// A one-shot trap (`PAGE_GUARD`): the first fault takes the trap off before it pulls.
        consume: bool,
    }

    impl Fake {
        fn new(units: usize, consume: bool) -> Fake {
            Fake {
                card: Mutex::new(vec![Vec::new(); units]),
                mem: (0..units)
                    .map(|_| (0..D).map(|_| AtomicU32::new(0)).collect())
                    .collect(),
                delivered: (0..units).map(|_| AtomicU64::new(0)).collect(),
                trapped: (0..units).map(|_| AtomicBool::new(false)).collect(),
                merges: AtomicUsize::new(0),
                gate: Mutex::new(None),
                consume,
            }
        }

        /// Flight `flight` writes `words` (dword, value) into `key`, atomically, on the card.
        fn flight(&self, key: u64, flight: u64, words: &[(usize, u32)]) {
            let mut card = self.card.lock().unwrap();
            for &(d, v) in words {
                card[key as usize].push((flight, d, v));
            }
        }

        fn newest(&self, key: u64) -> u64 {
            self.card.lock().unwrap()[key as usize]
                .last()
                .map_or(0, |w| w.0)
        }
    }

    impl Pages for Fake {
        fn fetch(&self, key: u64, _gen: u64) -> Fetched {
            let gate = self.gate.lock().unwrap().clone();
            if let Some(gate) = gate {
                gate.wait();
                gate.wait();
            }
            let card = self.card.lock().unwrap();
            let have = self.delivered[key as usize].load(Ordering::SeqCst);
            let mut got = Fetched::default();
            for &(g, d, v) in &card[key as usize] {
                if g > have {
                    got.words.push((d, v));
                    got.flight = got.flight.max(g);
                }
            }
            got
        }

        fn land(&self, key: u64, got: &Fetched) {
            self.merges.fetch_add(1, Ordering::SeqCst);
            let k = key as usize;
            for &(d, v) in &got.words {
                self.mem[k][d].store(v, Ordering::SeqCst);
            }
            if got.flight > 0 {
                self.delivered[k].fetch_max(got.flight, Ordering::SeqCst);
            }
            self.trapped[k].store(false, Ordering::SeqCst);
        }

        fn trap(&self, key: u64) {
            self.trapped[key as usize].store(true, Ordering::SeqCst);
        }
    }

    /// The title's access, as the hardware does it: faults into the table while the pages are trapped.
    fn read(t: &Table<Fake>, key: u64, d: usize) -> u32 {
        let k = key as usize;
        for _ in 0..1_000_000 {
            if !t.pages.trapped[k].load(Ordering::SeqCst) {
                return t.pages.mem[k][d].load(Ordering::SeqCst);
            }
            if t.pages.consume {
                t.pages.trapped[k].store(false, Ordering::SeqCst);
            }
            t.access(key);
        }
        panic!("a read never went on");
    }

    fn write(t: &Table<Fake>, key: u64, d: usize, v: u32) {
        let k = key as usize;
        for _ in 0..1_000_000 {
            if !t.pages.trapped[k].load(Ordering::SeqCst) {
                t.pages.mem[k][d].store(v, Ordering::SeqCst);
                return;
            }
            if t.pages.consume {
                t.pages.trapped[k].store(false, Ordering::SeqCst);
            }
            t.access(key);
        }
        panic!("a write never went on");
    }

    fn table(units: usize) -> Table<Fake> {
        Table::new(Fake::new(units, false), Duration::from_secs(5))
    }

    #[test]
    fn a_unit_goes_owned_pulled_clean_and_owned_again() {
        let t = table(1);
        assert_eq!(t.ledger.state(0), State::Clean);
        // Nothing is owed: an access goes on.
        assert_eq!(t.access(0), Access::Clean);
        // Flight 1 wrote dword 3: the unit is owned, the pages trapped, nothing delivered.
        t.pages.flight(0, 1, &[(3, 11)]);
        assert_eq!(t.gpu_wrote(0, 1), Own::Owned);
        assert_eq!(t.ledger.state(0), State::Owned);
        assert!(t.pages.trapped[0].load(Ordering::SeqCst));
        assert_eq!(t.pages.mem[0][3].load(Ordering::SeqCst), 0);
        // The first read pulls: the bytes of the flight are there and the pages are released.
        assert_eq!(read(&t, 0, 3), 11);
        assert_eq!(t.ledger.state(0), State::Clean);
        assert!(!t.pages.trapped[0].load(Ordering::SeqCst));
        assert_eq!(t.pages.merges.load(Ordering::SeqCst), 1);
        // A later access goes on with nothing to do.
        assert_eq!(t.access(0), Access::Clean);
        // Flight 2 writes again: owned again (re-owned), pulled again with only what is new.
        t.pages.flight(0, 2, &[(3, 22), (5, 55)]);
        assert_eq!(t.gpu_wrote(0, 2), Own::Owned);
        assert_eq!(read(&t, 0, 5), 55);
        assert_eq!(read(&t, 0, 3), 22);
        assert_eq!(t.pages.merges.load(Ordering::SeqCst), 2);
        assert_eq!(t.ledger.count(stat::OWNED), 2);
        assert_eq!(t.ledger.count(stat::PULLS), 2);
        assert_eq!(t.ledger.count(stat::ILLEGAL), 0);
    }

    #[test]
    fn a_flight_over_an_owned_unit_only_raises_the_generation() {
        let t = table(1);
        t.pages.flight(0, 1, &[(1, 1)]);
        assert_eq!(t.gpu_wrote(0, 1), Own::Owned);
        t.pages.flight(0, 2, &[(1, 2), (2, 2)]);
        assert_eq!(t.gpu_wrote(0, 2), Own::Replaced);
        t.pages.flight(0, 3, &[(1, 3)]);
        assert_eq!(t.gpu_wrote(0, 3), Own::Replaced);
        // One pull brings the newest of everything, once.
        assert_eq!(read(&t, 0, 1), 3);
        assert_eq!(read(&t, 0, 2), 2);
        assert_eq!(t.pages.merges.load(Ordering::SeqCst), 1);
        assert_eq!(t.ledger.count(stat::REPLACED), 2);
    }

    #[test]
    fn a_write_of_the_title_pulls_first_and_stands() {
        let t = table(1);
        t.pages.flight(0, 1, &[(3, 11), (4, 44)]);
        t.gpu_wrote(0, 1);
        // The title writes a dword the card wrote (a write faults as a read does): the pull comes first, then the
        // write, which nothing overwrites later; and a dword the card never writes.
        write(&t, 0, 3, 999);
        write(&t, 0, CARD + 1, 7);
        assert_eq!(t.pages.mem[0][3].load(Ordering::SeqCst), 999);
        assert_eq!(t.pages.mem[0][4].load(Ordering::SeqCst), 44);
        // The next flight brings only its own dwords: the title's stay.
        t.pages.flight(0, 2, &[(4, 45)]);
        t.gpu_wrote(0, 2);
        assert_eq!(read(&t, 0, 4), 45);
        assert_eq!(read(&t, 0, 3), 999);
        assert_eq!(read(&t, 0, CARD + 1), 7);
    }

    /// Runs `body` while a pull of unit 0 sits inside its fetch (the pull's thread has the unit and is held there);
    /// `body` gets the table and the barrier that lets the pull go on.
    fn during_a_pull(
        consume: bool,
        body: impl FnOnce(&Arc<Table<Fake>>, &Arc<Barrier>),
    ) -> (u32, Arc<Table<Fake>>) {
        let t = Arc::new(Table::new(Fake::new(1, consume), Duration::from_secs(5)));
        t.pages.flight(0, 1, &[(3, 11)]);
        t.gpu_wrote(0, 1);
        let gate = Arc::new(Barrier::new(2));
        *t.pages.gate.lock().unwrap() = Some(gate.clone());
        let first = {
            let t = t.clone();
            std::thread::spawn(move || read(&t, 0, 3))
        };
        // The pull is inside the fetch when the barrier is met once.
        gate.wait();
        *t.pages.gate.lock().unwrap() = None;
        assert_eq!(t.ledger.state(0), State::Pulling);
        body(&t, &gate);
        let value = first.join().unwrap();
        (value, t)
    }

    /// Red on the old trap: with a one-shot trap the first access takes it off and a second thread passes while the
    /// first is still bringing the bytes: it reads what title memory held.
    #[test]
    fn a_guard_that_the_first_access_consumes_lets_a_second_reader_see_old_bytes() {
        let mut seen = u32::MAX;
        let (first, t) = during_a_pull(true, |t, gate| {
            seen = read(t, 0, 3);
            gate.wait();
        });
        assert_eq!(
            seen, 0,
            "the second reader got through before the pull merged: the hole of PAGE_GUARD"
        );
        assert_eq!(first, 11);
        assert_eq!(t.ledger.state(0), State::Clean);
    }

    /// Green on the hard trap: the second thread waits for the pull and reads the bytes it brought.
    #[test]
    fn a_second_reader_waits_for_the_pull() {
        let mut second_saw = 0;
        let (first, t) = during_a_pull(false, |t, gate| {
            let second = {
                let t = t.clone();
                std::thread::spawn(move || read(&t, 0, 3))
            };
            // The second thread is waiting (it cannot have read: the pull holds the unit until the gate opens).
            let began = Instant::now();
            while t.ledger.count(stat::WAITS) == 0 && began.elapsed() < Duration::from_secs(5) {
                std::thread::yield_now();
            }
            assert_eq!(t.ledger.count(stat::WAITS), 1);
            assert!(!second.is_finished());
            gate.wait();
            second_saw = second.join().unwrap();
        });
        assert_eq!((first, second_saw), (11, 11));
        assert_eq!(t.ledger.state(0), State::Clean);
    }

    /// A GPU write announced while a pull is in progress waits for the pull and arms the unit again: the merge of the
    /// older bytes never comes after the landing of the newer ones, and the title's next access pulls the newer ones.
    #[test]
    fn a_flight_announced_during_a_pull_waits_and_owns_again() {
        let mut owned = None;
        let (first, t) = during_a_pull(false, |t, gate| {
            let announced = {
                let t = t.clone();
                std::thread::spawn(move || {
                    t.pages.flight(0, 2, &[(3, 22)]);
                    t.gpu_wrote(0, 2)
                })
            };
            let began = Instant::now();
            while t.ledger.count(stat::OWN_WAITS) == 0 && began.elapsed() < Duration::from_secs(5) {
                std::thread::yield_now();
            }
            assert_eq!(t.ledger.count(stat::OWN_WAITS), 1);
            gate.wait();
            owned = Some(announced.join().unwrap());
        });
        assert_eq!(owned, Some(Own::Owned));
        // The pull ran after the card had flight 2: it brought both, and the unit is trapped again for the flight
        // that was announced after it (a spurious pull later, never a stale read).
        assert_eq!(first, 22);
        assert_eq!(t.ledger.state(0), State::Owned);
        assert!(t.pages.trapped[0].load(Ordering::SeqCst));
        assert_eq!(read(&t, 0, 3), 22);
        assert_eq!(t.ledger.state(0), State::Clean);
        assert_eq!(t.ledger.count(stat::ILLEGAL), 0);
    }

    /// The thread that pulls does not come back: a waiter takes over after the patience, merges once, and the first
    /// thread's late bytes are dropped.
    #[test]
    fn a_waiter_takes_over_a_pull_that_does_not_end_and_the_late_pull_merges_nothing() {
        let t = Arc::new(Table::new(Fake::new(1, false), Duration::from_millis(40)));
        t.pages.flight(0, 1, &[(3, 11)]);
        t.gpu_wrote(0, 1);
        let gate = Arc::new(Barrier::new(2));
        *t.pages.gate.lock().unwrap() = Some(gate.clone());
        let slow = {
            let t = t.clone();
            std::thread::spawn(move || t.access(0))
        };
        gate.wait();
        // Only the slow thread uses the gate: the taker's fetch goes through.
        *t.pages.gate.lock().unwrap() = None;
        assert_eq!(
            read(&t, 0, 3),
            11,
            "the waiter took over and read the bytes"
        );
        assert_eq!(t.ledger.count(stat::TAKEOVERS), 1);
        assert_eq!(t.pages.merges.load(Ordering::SeqCst), 1);
        // The slow thread comes back with its bytes: nothing is merged.
        gate.wait();
        assert_eq!(slow.join().unwrap(), Access::Pulled);
        assert_eq!(t.pages.merges.load(Ordering::SeqCst), 1);
        assert_eq!(t.ledger.count(stat::LOST), 1);
    }

    #[test]
    fn a_unit_given_up_with_no_pull_is_clean_and_untrapped() {
        let l = Ledger::new();
        let trapped = AtomicBool::new(false);
        assert_eq!(
            l.own(7, 1, Duration::from_millis(1), || trapped
                .store(true, Ordering::SeqCst)),
            Own::Owned
        );
        assert!(trapped.load(Ordering::SeqCst));
        assert!(l.retire(7, || trapped.store(false, Ordering::SeqCst)));
        assert!(!trapped.load(Ordering::SeqCst));
        assert_eq!(l.state(7), State::Clean);
        // Events the protocol does not allow are counted: retiring a clean unit, finishing a pull nobody began.
        assert!(!l.retire(7, || {}));
        assert!(!l.finish(7));
        assert_eq!(l.count(stat::ILLEGAL), 2);
        // An own that waits for a pull that never ends gives up and says so.
        l.own(8, 1, Duration::from_millis(1), || {});
        assert!(matches!(l.begin(8), Begin::Pull { .. }));
        assert_eq!(l.own(8, 2, Duration::from_millis(20), || {}), Own::Stuck);
        assert_eq!(l.count(stat::STUCK), 1);
    }

    #[test]
    fn the_byte_oracle_names_the_dwords_that_differ() {
        let a = vec![7u8; 64];
        let mut b = a.clone();
        assert_eq!(diff(&a, &b), Diff::default());
        b[8] = 1;
        b[60] = 2;
        // A moved byte pair that a sum would not see: swapped values, same total.
        let d = diff(&a, &b);
        assert_eq!((d.dwords, d.first, d.last), (2, 8, 60));
        let mut c = a.clone();
        c.swap(0, 1);
        assert_eq!(
            diff(&a, &c),
            Diff::default(),
            "equal bytes swapped are equal bytes"
        );
        let mut e = vec![1u8, 2, 0, 0];
        let f = vec![2u8, 1, 0, 0];
        assert_eq!(
            diff(&e, &f).dwords,
            1,
            "the same sum, other bytes: a difference"
        );
        e.clear();
        assert_eq!(diff(&e, &f), Diff::default());
    }

    /// 40 episodes with a fixed seed each: a GPU thread that runs flights (writes on the card, announces, then sets the
    /// fence), two title readers that check I1 against the fences they have seen, a title writer on the dwords the card
    /// never writes, and a thread that lands what is owed now and then (the kernel hooks and the panic button of stage
    /// 2). At the end everything is landed and title memory is what the card holds.
    #[test]
    fn no_read_after_a_fence_returns_older_bytes_whatever_the_interleaving() {
        const UNITS: usize = 4;
        const FLIGHTS: u64 = 150;
        for seed in 1..=40u64 {
            let t = Arc::new(Table::new(Fake::new(UNITS, false), Duration::from_secs(10)));
            // What a reader must at least see in each dword, raised after the flight is announced: the fence.
            let floor: Arc<Vec<Vec<AtomicU32>>> = Arc::new(
                (0..UNITS)
                    .map(|_| (0..CARD).map(|_| AtomicU32::new(0)).collect())
                    .collect(),
            );
            let done = Arc::new(AtomicBool::new(false));
            let rng = |s: &mut u64| {
                *s ^= *s << 13;
                *s ^= *s >> 7;
                *s ^= *s << 17;
                *s
            };
            let gpu = {
                let (t, floor) = (t.clone(), floor.clone());
                std::thread::spawn(move || {
                    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    for g in 1..=FLIGHTS {
                        let key = rng(&mut s) % UNITS as u64;
                        let n = 1 + rng(&mut s) % 3;
                        let words: Vec<(usize, u32)> = (0..n)
                            .map(|_| ((rng(&mut s) % CARD as u64) as usize, g as u32))
                            .collect();
                        t.pages.flight(key, g, &words);
                        // Announce (arm-before-fence), then the fence: the floor of every dword the flight wrote.
                        assert_ne!(t.gpu_wrote(key, g), Own::Stuck);
                        for &(d, v) in &words {
                            floor[key as usize][d].fetch_max(v, Ordering::SeqCst);
                        }
                        if rng(&mut s) % 4 == 0 {
                            std::thread::yield_now();
                        }
                    }
                })
            };
            let readers: Vec<_> = (0..2u64)
                .map(|r| {
                    let (t, floor, done) = (t.clone(), floor.clone(), done.clone());
                    std::thread::spawn(move || {
                        let mut s = (seed << 8 | r).wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1;
                        while !done.load(Ordering::SeqCst) {
                            let key = rng(&mut s) % UNITS as u64;
                            let d = (rng(&mut s) % CARD as u64) as usize;
                            let min = floor[key as usize][d].load(Ordering::SeqCst);
                            let got = read(&t, key, d);
                            assert!(
                                got >= min,
                                "seed {seed}: unit {key} dword {d}: read {got} after the fence of flight {min}"
                            );
                            assert!(u64::from(got) <= t.pages.newest(key), "a value from the future");
                        }
                    })
                })
                .collect();
            let writer = {
                let (t, done) = (t.clone(), done.clone());
                std::thread::spawn(move || {
                    let mut s = seed.wrapping_mul(0xA24B_AED4_963E_E407) | 1;
                    let mut last = vec![0u32; UNITS * (D - CARD)];
                    let mut n = 1u32;
                    while !done.load(Ordering::SeqCst) {
                        let key = rng(&mut s) % UNITS as u64;
                        let d = CARD + (rng(&mut s) % (D - CARD) as u64) as usize;
                        n += 1;
                        write(&t, key, d, n);
                        last[key as usize * (D - CARD) + d - CARD] = n;
                    }
                    last
                })
            };
            let lander = {
                let (t, done) = (t.clone(), done.clone());
                std::thread::spawn(move || {
                    while !done.load(Ordering::SeqCst) {
                        t.finish_all();
                        std::thread::yield_now();
                    }
                })
            };
            gpu.join().unwrap();
            // A moment for the readers to meet the last flights, then stop.
            std::thread::sleep(Duration::from_millis(2));
            done.store(true, Ordering::SeqCst);
            for r in readers {
                r.join().unwrap();
            }
            lander.join().unwrap();
            let last = writer.join().unwrap();
            t.finish_all();
            // I5: everything landed; title memory equals the card where the card wrote, and the title's own stay.
            assert!(t.ledger.owed().is_empty(), "seed {seed}: units still owed");
            let card = t.pages.card.lock().unwrap();
            for key in 0..UNITS {
                let mut want = vec![0u32; CARD];
                for &(_, d, v) in &card[key] {
                    want[d] = v;
                }
                for d in 0..CARD {
                    assert_eq!(
                        t.pages.mem[key][d].load(Ordering::SeqCst),
                        want[d],
                        "seed {seed}: unit {key} dword {d} after everything landed"
                    );
                }
                for d in CARD..D {
                    assert_eq!(
                        t.pages.mem[key][d].load(Ordering::SeqCst),
                        last[key * (D - CARD) + d - CARD],
                        "seed {seed}: the title's write to unit {key} dword {d} was lost"
                    );
                }
            }
            assert_eq!(t.ledger.count(stat::ILLEGAL), 0);
            assert_eq!(t.ledger.count(stat::STUCK), 0);
            assert_eq!(
                t.ledger.count(stat::TAKEOVERS),
                0,
                "seed {seed}: a pull took 10 s"
            );
        }
    }
}

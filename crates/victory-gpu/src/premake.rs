//! First use of a title buffer, made ahead (`VICTORY_PREMAKE`, off; live in the A/B; PREMAKE1).
//!
//! The first time a list names a title buffer, the thread that translates the list makes its copy
//! (`shadow::make_copy`): the PC's side of it is a piece cut from a block of memory made once, or, when no block with
//! room stands, an allocation of its own that is made resident and waited for in the one-at-a-time batch (1 to 5 ms
//! each; the scene entry makes some thousands). The translators are blocked, not computing, in exactly the operations
//! that first use is made of (`make_twinned`, `shadow lookup`: XLATE1), so the PC's side is made here, by a thread of
//! ours below the title's in priority, before the translator comes.
//!
//! What is made ahead is a SPARE: a buffer in the PC's memory of the size a title buffer's copy will need, nothing
//! more. `shadow::make_copy` takes a spare of its size instead of asking the host for one. So nothing that decides
//! anything is made ahead: whether the copy also has a card side (the card's room, the cap, the small buffers' budget),
//! the refresh of its bytes (done when the list is submitted, as ever, from the title's memory as it is then: a spare
//! holds no title bytes, so a write the title makes after the spare was made is no concern of it), the registration of
//! the copy in the table of buffers, the claim that keeps one maker of a copy at a time. A translator that arrives
//! before the helper finds no spare and makes its own, as before; a spare is the same bytes as a fresh buffer (zero),
//! so which buffer takes it does not matter and a spare may serve any copy of its size.
//!
//! Where the hints come from: the title's writes of descriptors that name a buffer (`create_cbv`, `create_srv`,
//! `create_uav`: the title is about to use it, and the translators come to the list that holds the descriptor some
//! milliseconds to seconds later) and, with bit 2, the registration of a buffer. Each hint is one address; a table of
//! 64 KiB granules already offered keeps the title's thread from queueing a buffer twice.
//!
//! Bounded: the helper makes at most [`Budget`]'s items and bytes in one frame (the frame the host counts), holds at
//! most `VICTORY_PREMAKE_MB` of spares (default 256), lets a spare go after `VICTORY_PREMAKE_TTL_S` seconds unused
//! (20), makes none while the PC is at a critical commit, and none for a buffer a title's buffer in place or the zero-copy
//! classes would serve. Counted: queued, made (and bytes), hit (a copy took a spare), missed (a copy made its own
//! while the switch was on), wasted (a spare let go unused), the helper's milliseconds; and, always, how long the
//! card's verdict on a copy takes and why it said no (the room, the cap): CUT10 saw ~2,900 refusals in the entry's
//! 0.4 s and asked what each costs.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Descriptor writes that name a buffer are hints.
pub(crate) const VIEWS: u8 = 1;
/// The registration of a title buffer is a hint.
pub(crate) const REGISTERED: u8 = 2;

fn level_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("") | Some("0") => 0,
        Some(text) => text.parse::<u8>().map_or(VIEWS, |n| n.min(VIEWS | REGISTERED)),
    }
}

/// The hints taken: 0 none (the default), bit 1 descriptor writes, bit 2 registrations; `VICTORY_PREMAKE=1` is the first.
pub(crate) fn level() -> u8 {
    crate::ab::live_value!("VICTORY_PREMAKE", u8, level_of)
}

/// A spare is let go after this many seconds unused.
fn ttl_ms() -> u64 {
    static TTL: OnceLock<u64> = OnceLock::new();
    *TTL.get_or_init(|| env_u64("VICTORY_PREMAKE_TTL_S", 20).max(1) * 1000)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

// ------------------------------------------------------------------------------------------------------------------
// The pure parts (tested).

/// The granules (64 KiB) of title memory already offered, direct-mapped: a title thread offers an address with one load
/// and, the first time, one store.
pub(crate) struct Seen {
    slots: Box<[AtomicU32]>,
    mask: usize,
}

impl Seen {
    pub(crate) fn new(bits: u32) -> Seen {
        Seen { slots: (0..1usize << bits).map(|_| AtomicU32::new(0)).collect(), mask: (1usize << bits) - 1 }
    }

    fn at(&self, granule: u64) -> (&AtomicU32, u32) {
        let index = (granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & self.mask;
        (&self.slots[index], (granule as u32).wrapping_add(1).max(1))
    }

    /// Whether `granule` is new (it is noted).
    pub(crate) fn offer(&self, granule: u64) -> bool {
        let (slot, tag) = self.at(granule);
        if slot.load(Relaxed) == tag {
            return false;
        }
        slot.store(tag, Relaxed);
        true
    }

    /// `granule` is offered again when it comes.
    pub(crate) fn forget(&self, granule: u64) {
        let (slot, tag) = self.at(granule);
        if slot.load(Relaxed) == tag {
            slot.store(0, Relaxed);
        }
    }

    /// The granules of `[start, start + len)` are offered again when they come (a buffer registered or gone: whatever is
    /// there next is another buffer).
    pub(crate) fn forget_range(&self, start: u64, len: u64) {
        let (first, last) = (start >> 16, start.saturating_add(len.max(1) - 1) >> 16);
        if last - first >= 4096 {
            for slot in self.slots.iter() {
                slot.store(0, Relaxed);
            }
            return;
        }
        for granule in first..=last {
            self.forget(granule);
        }
    }
}

/// The addresses to look at, oldest first, at most `cap`.
pub(crate) struct Fifo {
    queue: VecDeque<u64>,
    cap: usize,
}

impl Fifo {
    pub(crate) fn new(cap: usize) -> Fifo {
        Fifo { queue: VecDeque::new(), cap }
    }

    /// Whether `address` was put in (not when full).
    pub(crate) fn push(&mut self, address: u64) -> bool {
        if self.queue.len() >= self.cap {
            return false;
        }
        self.queue.push_back(address);
        true
    }

    pub(crate) fn pop(&mut self) -> Option<u64> {
        self.queue.pop_front()
    }

    /// An address the helper could not serve yet goes back to the front.
    pub(crate) fn put_back(&mut self, address: u64) {
        self.queue.push_front(address);
    }

    pub(crate) fn len(&self) -> usize {
        self.queue.len()
    }
}

/// What the helper may make in a frame, and in all.
pub(crate) struct Budget {
    frame: u64,
    items: u32,
    bytes: u64,
    pub(crate) max_items: u32,
    pub(crate) max_bytes: u64,
    pub(crate) max_held: u64,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Verdict {
    Go,
    /// The frame's share is used: the next frame.
    NextFrame,
    /// The spares held are at the most: until some are taken or let go.
    Full,
}

impl Budget {
    pub(crate) fn new(max_items: u32, max_bytes: u64, max_held: u64) -> Budget {
        Budget { frame: u64::MAX, items: 0, bytes: 0, max_items, max_bytes, max_held }
    }

    /// Whether one more of `size` bytes may be made in `frame`, with `held` bytes of spares now; if so it is charged.
    pub(crate) fn admit(&mut self, frame: u64, size: u64, held: u64) -> Verdict {
        if frame != self.frame {
            (self.frame, self.items, self.bytes) = (frame, 0, 0);
        }
        if held.saturating_add(size) > self.max_held {
            return Verdict::Full;
        }
        // (The first of a frame goes whatever its size: a buffer bigger than the share would never be made.)
        if self.items > 0 && (self.items >= self.max_items || self.bytes.saturating_add(size) > self.max_bytes) {
            return Verdict::NextFrame;
        }
        self.items += 1;
        self.bytes = self.bytes.saturating_add(size);
        Verdict::Go
    }
}

struct Spare<T> {
    key: (u64, usize),
    size: u64,
    made: u64,
    what: T,
}

/// The spares: by size, and which buffers (by key) have one outstanding.
pub(crate) struct Book<T> {
    by_size: HashMap<u64, VecDeque<Spare<T>>>,
    prepared: HashSet<(u64, usize)>,
    count: u64,
    bytes: u64,
}

impl<T> Book<T> {
    pub(crate) fn new() -> Book<T> {
        Book { by_size: HashMap::new(), prepared: HashSet::new(), count: 0, bytes: 0 }
    }

    /// Whether a spare for the buffer `key` is not made already.
    pub(crate) fn wants(&self, key: (u64, usize)) -> bool {
        !self.prepared.contains(&key)
    }

    pub(crate) fn put(&mut self, key: (u64, usize), size: u64, now: u64, what: T) {
        self.prepared.insert(key);
        self.by_size.entry(size).or_default().push_back(Spare { key, size, made: now, what });
        self.count += 1;
        self.bytes += size;
    }

    /// The oldest spare of `size` bytes.
    pub(crate) fn take(&mut self, size: u64) -> Option<T> {
        let spares = self.by_size.get_mut(&size)?;
        let spare = spares.pop_front()?;
        if spares.is_empty() {
            self.by_size.remove(&size);
        }
        self.prepared.remove(&spare.key);
        self.count -= 1;
        self.bytes -= spare.size;
        Some(spare.what)
    }

    /// The buffer `key` is gone: its spares are let go (returned, to drop outside the lock) with their sizes.
    pub(crate) fn drop_key(&mut self, key: (u64, usize)) -> Vec<(T, u64)> {
        if !self.prepared.remove(&key) {
            return Vec::new();
        }
        let mut gone = Vec::new();
        for spares in self.by_size.values_mut() {
            let mut i = 0;
            while i < spares.len() {
                if spares[i].key == key {
                    let spare = spares.remove(i).expect("in range");
                    self.count -= 1;
                    self.bytes -= spare.size;
                    gone.push((spare.what, spare.size));
                } else {
                    i += 1;
                }
            }
        }
        self.by_size.retain(|_, spares| !spares.is_empty());
        gone
    }

    /// The spares made `ttl` milliseconds ago or before `now`.
    pub(crate) fn expire(&mut self, now: u64, ttl: u64) -> Vec<(T, u64)> {
        let mut gone = Vec::new();
        for spares in self.by_size.values_mut() {
            while spares.front().is_some_and(|s| now.saturating_sub(s.made) >= ttl) {
                let spare = spares.pop_front().expect("checked");
                self.prepared.remove(&spare.key);
                self.count -= 1;
                self.bytes -= spare.size;
                gone.push((spare.what, spare.size));
            }
        }
        self.by_size.retain(|_, spares| !spares.is_empty());
        gone
    }

    pub(crate) fn held(&self) -> (u64, u64) {
        (self.count, self.bytes)
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The counters.

/// Indices of [`COUNT`].
mod c {
    /// Hints queued, hints that found the queue full.
    pub const QUEUED: usize = 0;
    pub const FULL: usize = 1;
    /// What the helper did with a hint: its buffer's copy was there, it was not a buffer to make a spare for, a spare was
    /// there already.
    pub const ALREADY: usize = 2;
    pub const ELSEWHERE: usize = 3;
    pub const HAD_SPARE: usize = 4;
    /// Turns the helper waited: the frame's share was used, the spares held were at the most, the PC was short of memory.
    pub const NEXT_FRAME: usize = 5;
    pub const HELD_FULL: usize = 6;
    pub const PRESSURE: usize = 7;
    /// Spares made, their bytes, failures.
    pub const MADE: usize = 8;
    pub const MADE_BYTES: usize = 9;
    pub const FAILED: usize = 10;
    /// A copy took a spare (and its bytes); a copy made its own with the switch on.
    pub const HIT: usize = 11;
    pub const HIT_BYTES: usize = 12;
    pub const MISS: usize = 13;
    pub const MISS_BYTES: usize = 14;
    /// Spares let go unused (expired, or their buffer went) and their bytes.
    pub const WASTED: usize = 15;
    pub const WASTED_BYTES: usize = 16;
    /// The helper's wall nanoseconds making spares.
    pub const HELPER_NS: usize = 17;
    pub const N: usize = 18;
}

static COUNT: [AtomicU64; c::N] = [const { AtomicU64::new(0) }; c::N];

fn add(i: usize, n: u64) {
    COUNT[i].fetch_add(n, Relaxed);
}

/// The card's verdict on a copy ([`crate::shadow`]'s `card_room_for`), by what it was: calls and nanoseconds.
pub(crate) const ROOM: usize = 0;
pub(crate) const CAP: usize = 1;
pub(crate) const MADE_CARD: usize = 2;
pub(crate) const NOT_ASKED: usize = 3;
const WHYS: [&str; 4] = ["no room on the card", "cap of the copies", "made on the card", "not a card copy by size"];
static VERDICT: [(AtomicU64, AtomicU64); 4] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 4];
/// The system's video memory queries inside those verdicts: calls and nanoseconds.
static VIDEO: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

thread_local! {
    static WHY: std::cell::Cell<usize> = const { std::cell::Cell::new(NOT_ASKED) };
}

/// The verdict this thread is making is a refusal for `why` (or made a copy on the card).
pub(crate) fn why(why: usize) {
    let _ = WHY.try_with(|w| w.set(why));
}

/// A verdict took `took`; what it was is what [`why`] last said on this thread.
pub(crate) fn verdict(took: Duration) {
    let why = WHY.try_with(|w| w.replace(NOT_ASKED)).unwrap_or(NOT_ASKED);
    VERDICT[why].0.fetch_add(1, Relaxed);
    VERDICT[why].1.fetch_add(took.as_nanos() as u64, Relaxed);
}

/// A query of the system's video memory took `took`.
pub(crate) fn video(took: Duration) {
    VIDEO.0.fetch_add(1, Relaxed);
    VIDEO.1.fetch_add(took.as_nanos() as u64, Relaxed);
}

// ------------------------------------------------------------------------------------------------------------------
// The hints, the spares and the helper.

fn seen() -> &'static Seen {
    static SEEN: OnceLock<Seen> = OnceLock::new();
    SEEN.get_or_init(|| Seen::new(16))
}

/// Hints waiting, and the helper's bell.
static QUEUE: Mutex<Option<Fifo>> = Mutex::new(None);
static BELL: Condvar = Condvar::new();
/// Spares held, for a quick look by the copies (no lock when there are none).
static HELD: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
mod held {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    /// A spare: the buffer and its mapping.
    pub(super) struct Held(pub ID3D12Resource, pub *mut u8);
    // SAFETY: a buffer of ours, mapped for good: nobody else has the pointer until it is taken.
    unsafe impl Send for Held {}
}

#[cfg(windows)]
use held::Held;

#[cfg(windows)]
static BOOK: Mutex<Option<Book<Held>>> = Mutex::new(None);

#[cfg(windows)]
fn book() -> std::sync::MutexGuard<'static, Option<Book<Held>>> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

fn epoch_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// What the helper may do with a hint: the buffer's key and the size of its copy, or why not.
pub(crate) enum Target {
    Make((u64, usize), u64),
    /// The copy is made.
    Already,
    /// Not a title buffer (or one served in place, or not a copy of ours).
    Elsewhere,
}

/// A hint: the title wrote a descriptor that names `address` (a buffer's address; a constant buffer's, a view's).
#[inline]
pub(crate) fn note_address(address: u64) {
    if level() & VIEWS == 0 {
        return;
    }
    offer(address);
}

fn offer(address: u64) {
    if !seen().offer(address >> 16) {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let queue = queue.get_or_insert_with(|| Fifo::new(16384));
    if queue.push(address) {
        add(c::QUEUED, 1);
        BELL.notify_one();
    } else {
        // (Offered again when it comes: it was not taken.)
        seen().forget(address >> 16);
        add(c::FULL, 1);
    }
}

/// A title buffer was registered at `start`: whatever is there next is another buffer; with bit 2 it is a hint.
pub(crate) fn note_registered(start: u64, len: u64) {
    start_helper();
    seen().forget_range(start, len);
    if level() & REGISTERED != 0 {
        offer(start);
    }
}

/// The buffer at `start` (title resource `resource`) was released: its spare, if it has one, is let go.
#[cfg(windows)]
pub(crate) fn note_gone(start: u64, resource: usize, len: u64) {
    seen().forget_range(start, len);
    if HELD.load(Relaxed) == 0 {
        return;
    }
    let gone = book().as_mut().map(|b| b.drop_key((start, resource))).unwrap_or_default();
    wasted(gone);
}

#[cfg(windows)]
fn wasted(gone: Vec<(Held, u64)>) {
    if gone.is_empty() {
        return;
    }
    add(c::WASTED, gone.len() as u64);
    add(c::WASTED_BYTES, gone.iter().map(|g| g.1).sum());
    sync_held();
    // (Dropped here, outside the lock: the pool's piece goes back when the last reference goes.)
    drop(gone);
}

#[cfg(windows)]
fn sync_held() {
    let n = book().as_ref().map_or(0, |b| b.held().0);
    HELD.store(n, Relaxed);
}

/// A copy of a title buffer needs the PC's side of `size` bytes: a spare, if one is made.
#[cfg(windows)]
pub(crate) fn take(size: u64) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, *mut u8)> {
    if HELD.load(Relaxed) > 0 {
        let taken = {
            let mut book = book();
            let taken = book.as_mut().and_then(|b| b.take(size));
            HELD.store(book.as_ref().map_or(0, |b| b.held().0), Relaxed);
            taken
        };
        if let Some(Held(buffer, data)) = taken {
            add(c::HIT, 1);
            add(c::HIT_BYTES, size);
            return Some((buffer, data));
        }
    }
    if level() != 0 {
        add(c::MISS, 1);
        add(c::MISS_BYTES, size);
    }
    None
}

/// Starts the helper (once).
#[cfg(windows)]
pub(crate) fn start_helper() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // (A diagnostics build counts the card's verdicts whatever the switch says: its line is the "before".)
        if !cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_PREMAKE").is_none() {
            return;
        }
        let _ = std::thread::Builder::new().name("victory-premake".into()).spawn(run);
    });
}

#[cfg(not(windows))]
pub(crate) fn start_helper() {}

#[cfg(windows)]
fn run() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let mut budget = Budget::new(
        env_u64("VICTORY_PREMAKE_ITEMS", 256).clamp(1, 65536) as u32,
        env_u64("VICTORY_PREMAKE_FRAME_MB", 64).max(1) << 20,
        env_u64("VICTORY_PREMAKE_MB", 256).max(1) << 20,
    );
    // The biggest buffer a spare is made for.
    let most = env_u64("VICTORY_PREMAKE_MAX_KB", 8192).max(64) << 10;
    let (mut swept, mut said) = (Instant::now(), Instant::now());
    let mut last = [0u64; c::N];
    let mut last_verdicts = [(0u64, 0u64); 4];
    let mut last_video = (0u64, 0u64);
    let mut last_card = [0u64; 3];
    loop {
        // Waits for a hint, or half a second for the sweep and the line.
        let mut hint = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if queue.as_ref().is_none_or(|q| q.len() == 0) {
                queue = BELL.wait_timeout(queue, Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0;
            }
            queue.as_mut().and_then(Fifo::pop)
        };
        if swept.elapsed() >= Duration::from_millis(500) {
            swept = Instant::now();
            let gone = book().as_mut().map(|b| b.expire(epoch_ms(), ttl_ms())).unwrap_or_default();
            wasted(gone);
        }
        if said.elapsed() >= Duration::from_secs(5) {
            say(&mut said, &mut last, &mut last_verdicts, &mut last_video, &mut last_card);
        }
        if level() == 0 {
            // (Off, in the A/B: what was queued is not wanted now.)
            if hint.is_some() {
                let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(q) = queue.as_mut() {
                    while q.pop().is_some() {}
                }
            }
            continue;
        }
        while let Some(address) = hint.take() {
            let (key, size) = match crate::shadow::premake_target(address) {
                Target::Make(key, size) if size <= most => (key, size),
                Target::Make(..) | Target::Elsewhere => {
                    add(c::ELSEWHERE, 1);
                    hint = next();
                    continue;
                }
                Target::Already => {
                    add(c::ALREADY, 1);
                    hint = next();
                    continue;
                }
            };
            if !book().get_or_insert_with(Book::new).wants(key) {
                add(c::HAD_SPARE, 1);
                hint = next();
                continue;
            }
            if crate::residency::critical_commit() {
                add(c::PRESSURE, 1);
                back(address);
                std::thread::sleep(Duration::from_millis(20));
                break;
            }
            let held = book().as_ref().map_or(0, |b| b.held().1);
            match budget.admit(crate::frame::current(), size, held) {
                Verdict::Go => {}
                verdict => {
                    add(if verdict == Verdict::Full { c::HELD_FULL } else { c::NEXT_FRAME }, 1);
                    back(address);
                    std::thread::sleep(Duration::from_millis(if verdict == Verdict::Full { 25 } else { 2 }));
                    break;
                }
            }
            let began = Instant::now();
            let made = crate::host::host().and_then(|host| host.shared_buffer(size));
            add(c::HELPER_NS, began.elapsed().as_nanos() as u64);
            match made {
                Some((buffer, data)) => {
                    add(c::MADE, 1);
                    add(c::MADE_BYTES, size);
                    let mut book = book();
                    let b = book.get_or_insert_with(Book::new);
                    b.put(key, size, epoch_ms(), Held(buffer, data));
                    HELD.store(b.held().0, Relaxed);
                }
                None => add(c::FAILED, 1),
            }
            hint = next();
        }
    }
}

#[cfg(windows)]
fn next() -> Option<u64> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(Fifo::pop)
}

#[cfg(windows)]
fn back(address: u64) {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| Fifo::new(16384)).put_back(address);
}

/// The line, every five seconds, while anything counted moved.
#[cfg(windows)]
fn say(
    said: &mut Instant,
    last: &mut [u64; c::N],
    last_verdicts: &mut [(u64, u64); 4],
    last_video: &mut (u64, u64),
    last_card: &mut [u64; 3],
) {
    let secs = said.elapsed().as_secs_f64().max(0.001);
    *said = Instant::now();
    let now: Vec<u64> = COUNT.iter().map(|n| n.load(Relaxed)).collect();
    let d = |i: usize| now[i] - last[i];
    let verdicts: Vec<(u64, u64)> = VERDICT.iter().map(|v| (v.0.load(Relaxed), v.1.load(Relaxed))).collect();
    let video = (VIDEO.0.load(Relaxed), VIDEO.1.load(Relaxed));
    // The causes the code itself counts (cumulative there): turned down for the card's room, for the cap.
    let [capped, left, refused, _] = crate::shadow::left_in_pc();
    let card = [capped, left, refused];
    let moved = (0..c::N).any(|i| now[i] != last[i]) || verdicts.iter().zip(last_verdicts.iter()).any(|(a, b)| a.0 != b.0);
    if moved {
        let (spares, spare_bytes) = book().as_ref().map_or((0, 0), |b| b.held());
        let mut by_why = String::new();
        for (i, name) in WHYS.iter().enumerate() {
            let (calls, ns) = (verdicts[i].0 - last_verdicts[i].0, verdicts[i].1 - last_verdicts[i].1);
            if calls > 0 {
                by_why.push_str(&format!(
                    "{name} {calls} ({:.2} ms, {:.0} us each), ",
                    ns as f64 / 1e6,
                    ns as f64 / 1e3 / calls as f64
                ));
            }
        }
        let (video_calls, video_ns) = (video.0 - last_video.0, video.1 - last_video.1);
        tracing::info!(
            "premake (VICTORY_PREMAKE={}), last {secs:.1} s: hints queued {} ({} found the queue full), looked at: copy made already {}, \
             not made ahead {}, spare held already {}; waited: frame's share used {}, spares at the most {}, PC short of memory {}; spares made \
             {} ({:.1} MB, {} failed) in {:.1} ms of the helper; copies that took a spare {} ({:.1} MB), copies that made their own {} ({:.1} MB); \
             spares let go unused {} ({:.1} MB); held now {spares} ({:.1} MB). Card verdicts of a copy: {by_why}{} video memory queries {} ({:.2} ms); \
             refused for the card's room {} and by the cap {} more in the process ({} left in the PC's memory so far)",
            level(),
            d(c::QUEUED),
            d(c::FULL),
            d(c::ALREADY),
            d(c::ELSEWHERE),
            d(c::HAD_SPARE),
            d(c::NEXT_FRAME),
            d(c::HELD_FULL),
            d(c::PRESSURE),
            d(c::MADE),
            d(c::MADE_BYTES) as f64 / 1048576.0,
            d(c::FAILED),
            d(c::HELPER_NS) as f64 / 1e6,
            d(c::HIT),
            d(c::HIT_BYTES) as f64 / 1048576.0,
            d(c::MISS),
            d(c::MISS_BYTES) as f64 / 1048576.0,
            d(c::WASTED),
            d(c::WASTED_BYTES) as f64 / 1048576.0,
            spare_bytes as f64 / 1048576.0,
            if by_why.is_empty() { "none, " } else { "" },
            video_calls,
            video_ns as f64 / 1e6,
            card[2] - last_card[2],
            card[0] - last_card[0],
            card[1] >> 20
        );
    }
    *last = std::array::from_fn(|i| now[i]);
    for (l, v) in last_verdicts.iter_mut().zip(&verdicts) {
        *l = *v;
    }
    *last_video = video;
    *last_card = card;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_reads_bits() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("1")), VIEWS);
        assert_eq!(level_of(Some("2")), REGISTERED);
        assert_eq!(level_of(Some("3")), VIEWS | REGISTERED);
        assert_eq!(level_of(Some("9")), VIEWS | REGISTERED);
        assert_eq!(level_of(Some("yes")), VIEWS);
    }

    #[test]
    fn a_granule_is_offered_once_until_it_is_forgotten() {
        let seen = Seen::new(8);
        assert!(seen.offer(7));
        assert!(!seen.offer(7));
        assert!(seen.offer(8));
        seen.forget(7);
        assert!(seen.offer(7));
        // A buffer registered over granules 10..=12 makes them new again; the others stay.
        for g in 10..=13 {
            assert!(seen.offer(g));
        }
        seen.forget_range(10 << 16, 3 << 16);
        assert!(seen.offer(10) && seen.offer(11) && seen.offer(12));
        assert!(!seen.offer(13), "the granule after the range is untouched");
        // A range of a whole big buffer clears the table.
        seen.forget_range(0, 1 << 40);
        assert!(seen.offer(13) && seen.offer(7));
    }

    #[test]
    fn a_granule_that_collides_replaces_the_other_and_is_offered_again_after() {
        let seen = Seen::new(1);
        // Two slots: some pair of granules shares one.
        let (a, b) = (0..64u64).flat_map(|a| (a + 1..64).map(move |b| (a, b))).find(|&(a, b)| std::ptr::eq(seen.at(a).0, seen.at(b).0)).unwrap();
        assert!(seen.offer(a));
        assert!(seen.offer(b));
        assert!(seen.offer(a), "the slot holds the last: the first is offered again (a repeat, never a miss)");
    }

    #[test]
    fn the_queue_is_bounded_and_serves_in_order_and_puts_back_to_the_front() {
        let mut q = Fifo::new(2);
        assert!(q.push(1) && q.push(2));
        assert!(!q.push(3), "full: the hint is dropped, and counted by the caller");
        assert_eq!(q.pop(), Some(1));
        q.put_back(1);
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.pop(), Some(2));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn the_budget_holds_a_frame_to_its_items_and_bytes_and_the_spares_to_their_most() {
        let mut b = Budget::new(3, 10 << 20, 12 << 20);
        let mib = 1u64 << 20;
        assert_eq!(b.admit(5, 4 * mib, 0), Verdict::Go);
        assert_eq!(b.admit(5, 4 * mib, 4 * mib), Verdict::Go);
        // 9 held and 4 more would pass the most (12).
        assert_eq!(b.admit(5, 4 * mib, 9 * mib), Verdict::Full);
        // 8 made in the frame and 4 more would pass the frame's bytes (10).
        assert_eq!(b.admit(5, 4 * mib, 8 * mib), Verdict::NextFrame);
        assert_eq!(b.admit(5, 2 * mib, 8 * mib), Verdict::Go);
        assert_eq!(b.admit(5, mib, 8 * mib), Verdict::NextFrame, "three items are made");
        // The next frame has its own share.
        assert_eq!(b.admit(6, mib, 8 * mib), Verdict::Go);
        // The first of a frame goes whatever its size (it would never be made otherwise); the spares' most still holds.
        let mut b = Budget::new(8, 2 * mib, 100 * mib);
        assert_eq!(b.admit(1, 6 * mib, 0), Verdict::Go);
        assert_eq!(b.admit(1, mib, 6 * mib), Verdict::NextFrame);
        let mut b = Budget::new(8, 2 * mib, 4 * mib);
        assert_eq!(b.admit(1, 6 * mib, 0), Verdict::Full);
    }

    #[test]
    fn a_spare_serves_any_copy_of_its_size_oldest_first_and_frees_its_buffers_mark() {
        let mut book: Book<&str> = Book::new();
        let (a, b, c) = ((0x10000, 1), (0x20000, 2), (0x30000, 3));
        assert!(book.wants(a));
        book.put(a, 64 << 10, 0, "a");
        book.put(b, 64 << 10, 5, "b");
        book.put(c, 128 << 10, 6, "c");
        assert!(!book.wants(a) && !book.wants(b));
        assert_eq!(book.held(), (3, 256 << 10));
        assert_eq!(book.take(256 << 10), None, "no spare of that size");
        assert_eq!(book.take(64 << 10), Some("a"));
        assert!(book.wants(a), "its buffer may have another made");
        assert_eq!(book.take(64 << 10), Some("b"));
        assert_eq!(book.take(64 << 10), None);
        assert_eq!(book.held(), (1, 128 << 10));
    }

    #[test]
    fn a_spare_goes_with_its_buffer_and_after_its_time() {
        let mut book: Book<u32> = Book::new();
        book.put((1, 1), 64 << 10, 0, 10);
        book.put((2, 2), 64 << 10, 900, 20);
        book.put((3, 3), 128 << 10, 100, 30);
        let gone = book.drop_key((2, 2));
        assert_eq!(gone, vec![(20, 64 << 10)]);
        assert!(book.drop_key((2, 2)).is_empty(), "twice: nothing");
        assert!(book.wants((2, 2)));
        let mut late = book.expire(1000, 500);
        late.sort();
        assert_eq!(late, vec![(10, 64 << 10), (30, 128 << 10)], "made 1000 and 900 ms ago");
        assert_eq!(book.held(), (0, 0));
        assert!(book.expire(1_000_000, 1).is_empty());
    }

    /// The helper is told a buffer's copy size (its bytes up to 64 KiB) for a registered buffer that has no copy, and
    /// nothing for memory that is not a registered buffer or after the buffer is released.
    #[test]
    fn the_helper_is_given_the_size_of_a_registered_buffers_copy_and_nothing_for_other_memory() {
        let (resource, base) = (0x7e57_0001usize, 0x6e00_0000_0000u64);
        crate::shadow::register(resource, base, 100_000, false);
        match crate::shadow::premake_target(base + 10) {
            Target::Make(key, size) => {
                assert_eq!(key, (base, resource));
                assert_eq!(size, 131_072, "100,000 bytes rounded up to 64 KiB");
            }
            _ => panic!("a registered buffer with no copy is made for"),
        }
        assert!(matches!(crate::shadow::premake_target(base + 400_000), Target::Elsewhere));
        assert!(matches!(crate::shadow::premake_target(base - 1), Target::Elsewhere));
        crate::shadow::unregister(resource, base);
        assert!(matches!(crate::shadow::premake_target(base + 10), Target::Elsewhere));
    }

    /// Hints that arrive again and again for the same buffer (a table of constants, thousands of offsets in it) make
    /// one hint a granule, and a buffer registered again at the same place is hinted afresh.
    #[test]
    fn many_offsets_in_one_buffer_are_one_hint_until_the_buffer_is_replaced() {
        let seen = Seen::new(12);
        let base = 0x7000_0000_0000u64;
        let mut hints = 0;
        for off in (0..(1u64 << 16)).step_by(256) {
            hints += usize::from(seen.offer((base + off) >> 16));
        }
        assert_eq!(hints, 1);
        seen.forget_range(base, 1 << 16);
        assert!(seen.offer(base >> 16));
    }
}

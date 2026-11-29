//! What the title does with its shader-visible view heap, counted: the
//! highest slot it writes a view record to, which 4096-slot blocks of the heap
//! it touches at all (the console's heap has 1,245,184 slots, the host's
//! 1,000,000 at most on NVIDIA, tier 3 too), how many of those lie past the
//! slots the host mirrors, and how the draws read tables there.
//!
//! The numbers are cheap (a few relaxed atomics per record) and always kept;
//! [`Usage::line`] says them with the frame line, when they changed.
//!
//! Two of them answer the question "does the title use slots the host cannot
//! show": the highest slot a CALL of the API wrote (how near the title's own
//! views come to the host's last title slot) and the distinct positions
//! inside a block that the bytes copied in past the host's slots are found
//! at (the title's per-frame table ring writes a handful of fixed ones per
//! block: more positions would mean views of another kind past the host).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Slots in a block: the unit "distinct pages of the heap" counts in (the
/// title lays its per-frame table ring out in blocks of this size).
pub(crate) const BLOCK: u32 = 4096;

/// Words of the bitmap of positions inside a block.
const POSITION_WORDS: usize = BLOCK as usize / 64;

/// The positions [`Numbers::positions_seen`] lists.
pub(crate) const POSITIONS_LISTED: usize = 8;

/// Words of the bitmaps: blocks of every slot the strides table covers
/// (2^21 slots).
const WORDS: usize = (1 << 21) / BLOCK as usize / 64;

/// Tables read in place a thread counts before it adds them
/// ([`Usage::table`]).
const BATCH: u32 = 1024;

thread_local! {
    static IN_PLACE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// What was seen of one view heap of the title.
pub(crate) struct Usage {
    /// One more than the highest slot a view record was written to (0: none).
    top: AtomicU32,
    /// The blocks a view record was written to.
    blocks: [AtomicU64; WORDS],
    /// View records written to slots the host mirrors, and past them, by
    /// calls and copies of the API (`Create*View`, `CopyDescriptors*`).
    api: [AtomicU64; 2],
    /// One more than the highest slot a call of the API wrote a record to
    /// (0: none).
    api_top: AtomicU32,
    /// View records the title copied in as bytes (found by the heap sync)
    /// past the host's slots.
    bytes_past: AtomicU64,
    /// The positions inside a block (slot modulo [`BLOCK`]) such records were
    /// found at.
    positions: [AtomicU64; POSITION_WORDS],
    /// Tables a draw reads: read in place (every entry below the host's
    /// slots), made afresh from the title's records in dynamic slots because
    /// they reach past them.
    tables: [AtomicU64; 2],
    /// One more than the highest slot of a table's last entry a draw reads.
    table_top: AtomicU32,
    /// The time the draws spent making tables afresh because they reach past
    /// the host's slots, in ns (all threads; [`Usage::remake`]).
    remake_ns: AtomicU64,
    /// What those remakes are made of, in ns by [`Stage`], and how many there were, how many slots they made
    /// (`entries`) and how many of those the program names (`named`: what a table read only for the views it
    /// names would make).
    stage_ns: [AtomicU64; STAGES],
    remakes: [AtomicU64; 3],
    /// What [`Usage::line`] said last (a hash of the counters).
    said: AtomicU64,
}

impl Usage {
    pub(crate) const fn new() -> Self {
        Self {
            top: AtomicU32::new(0),
            blocks: [const { AtomicU64::new(0) }; WORDS],
            api: [const { AtomicU64::new(0) }; 2],
            api_top: AtomicU32::new(0),
            bytes_past: AtomicU64::new(0),
            positions: [const { AtomicU64::new(0) }; POSITION_WORDS],
            tables: [const { AtomicU64::new(0) }; 2],
            table_top: AtomicU32::new(0),
            remake_ns: AtomicU64::new(0),
            stage_ns: [const { AtomicU64::new(0) }; STAGES],
            remakes: [const { AtomicU64::new(0) }; 3],
            said: AtomicU64::new(0),
        }
    }

    /// A view record written at `index` by a call of the API; `host`: how
    /// many slots the host mirrors.
    pub(crate) fn written(&self, index: u32, host: u32) {
        self.api[usize::from(index >= host)].fetch_add(1, Relaxed);
        if index >= self.api_top.load(Relaxed) {
            self.api_top.fetch_max(index.saturating_add(1), Relaxed);
        }
        self.block(index);
    }

    /// A view record the title copied in as bytes at `index`, past the
    /// host's slots (those below are written by the sync and counted when
    /// the host makes them).
    pub(crate) fn found_past(&self, index: u32) {
        self.bytes_past.fetch_add(1, Relaxed);
        // The same few positions are found again every round: look before
        // writing, so the hot path does not take the line exclusively.
        let at = (index % BLOCK) as usize;
        let (word, bit) = (&self.positions[at / 64], 1u64 << (at % 64));
        if word.load(Relaxed) & bit == 0 {
            word.fetch_or(bit, Relaxed);
        }
        self.block(index);
    }

    /// A view record found at `index` below the host's slots.
    pub(crate) fn found(&self, index: u32) {
        self.block(index);
    }

    fn block(&self, index: u32) {
        self.top.fetch_max(index.saturating_add(1), Relaxed);
        let block = (index / BLOCK) as usize;
        if let Some(word) = self.blocks.get(block / 64) {
            word.fetch_or(1 << (block % 64), Relaxed);
        }
    }

    /// A draw reads a table whose last entry is slot `last`, `snapshot`: made
    /// afresh in dynamic slots (it reaches past the host's), else read in
    /// place.
    ///
    /// Called for every table of every draw from several threads: tables read
    /// in place are counted a thread at a time and added in batches of
    /// [`BATCH`] (up to `BATCH - 1` of each thread are not in the number yet),
    /// and the highest slot is only written when it climbs.
    pub(crate) fn table(&self, last: u32, snapshot: bool) {
        if snapshot {
            self.tables[1].fetch_add(1, Relaxed);
        } else {
            let n = IN_PLACE.with(|n| {
                n.set(n.get() + 1);
                n.get()
            });
            if n >= BATCH {
                IN_PLACE.with(|n| n.set(0));
                self.tables[0].fetch_add(u64::from(n), Relaxed);
            }
        }
        let top = last.saturating_add(1);
        if top > self.table_top.load(Relaxed) {
            self.table_top.fetch_max(top, Relaxed);
        }
    }

    /// A guard that adds the time it lives to what making tables afresh past
    /// the host's slots took ([`Numbers::remake_ns`]): the most a direct
    /// mapping of the title's whole heap could save the draws.
    pub(crate) fn remake(&self) -> Remake<'_> {
        let now = std::time::Instant::now();
        Remake {
            usage: self,
            begun: now,
            last: now,
        }
    }

    /// The numbers: highest slot written, blocks written, blocks written
    /// from `host` slots on (past the host's), records by the API below and
    /// past `host`, records copied as bytes past it, tables read in place and
    /// made afresh, the highest table slot.
    pub(crate) fn numbers(&self, host: u32) -> Numbers {
        let first = (host / BLOCK) as usize;
        let (mut all, mut past) = (0u32, 0u32);
        for (w, word) in self.blocks.iter().enumerate() {
            let bits = word.load(Relaxed);
            all += bits.count_ones();
            // Blocks from the one `host` lies in on (that one holds the
            // host's last slot and the first past it: counted past).
            let mask = match first.saturating_sub(w * 64) {
                0 => u64::MAX,
                n if n >= 64 => 0,
                n => u64::MAX << n,
            };
            past += (bits & mask).count_ones();
        }
        Numbers {
            top: self.top.load(Relaxed).saturating_sub(1),
            seen: self.top.load(Relaxed) != 0,
            blocks: all,
            blocks_past: past,
            api: [self.api[0].load(Relaxed), self.api[1].load(Relaxed)],
            api_top: self.api_top.load(Relaxed).saturating_sub(1),
            bytes_past: self.bytes_past.load(Relaxed),
            positions: self
                .positions
                .iter()
                .map(|w| w.load(Relaxed).count_ones())
                .sum(),
            positions_seen: self.positions_seen(),
            tables: [self.tables[0].load(Relaxed), self.tables[1].load(Relaxed)],
            table_top: self.table_top.load(Relaxed).saturating_sub(1),
            remake_ns: self.remake_ns.load(Relaxed),
            stage_ns: std::array::from_fn(|i| self.stage_ns[i].load(Relaxed)),
            remakes: std::array::from_fn(|i| self.remakes[i].load(Relaxed)),
            in_place: [PLACE_NS.load(Relaxed), PLACE_ENTRIES.load(Relaxed)],
        }
    }

    /// The lowest [`POSITIONS_LISTED`] positions inside a block the bytes
    /// past the host's slots were found at (`u32::MAX`: no more).
    fn positions_seen(&self) -> [u32; POSITIONS_LISTED] {
        let mut out = [u32::MAX; POSITIONS_LISTED];
        let mut n = 0;
        for (w, word) in self.positions.iter().enumerate() {
            let mut bits = word.load(Relaxed);
            while bits != 0 && n < POSITIONS_LISTED {
                out[n] = (w * 64) as u32 + bits.trailing_zeros();
                bits &= bits - 1;
                n += 1;
            }
        }
        out
    }

    /// Says [`Numbers`] (title heap of `title` slots, `host` of them
    /// mirrored, `pinned` past ones pinned) if they changed since the last
    /// time, once the title wrote any.
    pub(crate) fn line(&self, title: u32, host: u32, pinned: usize) {
        let n = self.numbers(host);
        if !n.seen {
            return;
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for v in [
            u64::from(n.top),
            u64::from(n.blocks),
            u64::from(n.blocks_past),
            n.api[0],
            n.api[1],
            u64::from(n.api_top),
            n.bytes_past,
            u64::from(n.positions),
            n.tables[0],
            n.tables[1],
            u64::from(n.table_top),
            n.remake_ns >> 20,
            pinned as u64,
            n.remakes[0],
        ] {
            hash = (hash ^ v).wrapping_mul(0x100_0000_01b3);
        }
        if self.said.swap(hash, Relaxed) == hash {
            return;
        }
        tracing::info!(
            title,
            host,
            highest = n.top,
            blocks = n.blocks,
            blocks_past = n.blocks_past,
            of_blocks = title.div_ceil(BLOCK),
            pinned,
            remake_ms = n.remake_ns / 1_000_000,
            call_top = n.api_top,
            call_room = i64::from(host) - i64::from(n.api_top) - 1,
            past_positions = n.positions,
            "title view heap use: view records were written up to slot {} ({} of {} blocks of {BLOCK} slots touched, {} of them from the host's {host} slots on); records by calls: {} below the host's slots, {} past them (pinned: {pinned}); \
             {} copied in as bytes past them; draws read {} tables in place and {} made afresh in dynamic slots (the highest table entry: slot {}), {} ms of all threads spent making them; the highest slot a call wrote is {} ({} slots under the host's last title slot), the bytes past the host's slots were found at {} positions of a block, the lowest {}",
            n.top,
            n.blocks,
            title.div_ceil(BLOCK),
            n.blocks_past,
            n.api[0],
            n.api[1],
            n.bytes_past,
            n.tables[0],
            n.tables[1],
            n.table_top,
            n.remake_ns / 1_000_000,
            n.api_top,
            i64::from(host) - i64::from(n.api_top) - 1,
            n.positions,
            listed(&n.positions_seen),
        );
        if n.remakes[0] != 0 {
            let ms = |stage: Stage| n.stage_ns[stage as usize] / 1_000_000;
            let per = |ns: u64, of: u64| {
                if of == 0 {
                    0.0
                } else {
                    ns as f64 / of as f64 / 1000.0
                }
            };
            tracing::info!(
                remakes = n.remakes[0],
                slots = n.remakes[1],
                named = n.remakes[2],
                "title view heap remakes (the tables made afresh because they reach past the host's slots): {} of them, {} slots made ({} of them named by the program), {:.1} us each; where the time went (ms of all threads): {} on the table's key and the list's own cache, {} on the ones the list had made already, {} finding dynamic slots, {} making and copying the slots; {}",
                n.remakes[0],
                n.remakes[1],
                n.remakes[2],
                per(n.remake_ns, n.remakes[0]),
                ms(Stage::Key),
                ms(Stage::Hit),
                ms(Stage::Alloc),
                ms(Stage::Fill),
                if n.in_place[1] == 0 {
                    "(VICTORY_REMAKE_PROFILE=1 times the tables read in place for comparison)"
                        .to_owned()
                } else {
                    format!(
                        "read in place (timed, VICTORY_REMAKE_PROFILE=1): {} entries in {} ms, {:.2} us an entry",
                        n.in_place[1],
                        n.in_place[0] / 1_000_000,
                        per(n.in_place[0], n.in_place[1])
                    )
                }
            );
        }
    }
}

/// The parts of making a table afresh, as [`Remake::mark`] splits the time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Up to the table's key and the list's cache having been asked.
    Key,
    /// The list had made it before: its entries brought up to date again.
    Hit,
    /// Finding the dynamic slots.
    Alloc,
    /// Making the slots from the records, and copying the descriptors.
    Fill,
}

const STAGES: usize = 4;

/// Time and entries of the tables read in place, when [`profile`] is on (all heaps).
static PLACE_NS: AtomicU64 = AtomicU64::new(0);
static PLACE_ENTRIES: AtomicU64 = AtomicU64::new(0);

/// Whether the tables read in place are timed too (`VICTORY_REMAKE_PROFILE=1`), to price a remake against them.
pub(crate) fn profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAKE_PROFILE").is_some_and(|v| v == "1"))
}

/// `entries` read in place took `ns` (one draw's tables).
pub(crate) fn in_place(ns: u64, entries: u64) {
    PLACE_NS.fetch_add(ns, Relaxed);
    PLACE_ENTRIES.fetch_add(entries, Relaxed);
}

/// `positions` said as a list ("none" when there are no positions).
fn listed(positions: &[u32; POSITIONS_LISTED]) -> String {
    let mut out: Vec<String> = positions
        .iter()
        .take_while(|&&p| p != u32::MAX)
        .map(u32::to_string)
        .collect();
    if out.is_empty() {
        out.push("none".into());
    }
    out.join(", ")
}

/// [`Usage::numbers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Numbers {
    pub top: u32,
    pub seen: bool,
    pub blocks: u32,
    pub blocks_past: u32,
    pub api: [u64; 2],
    /// The highest slot a call of the API wrote a record to.
    pub api_top: u32,
    pub bytes_past: u64,
    /// How many positions of a block the bytes past the host's slots were
    /// found at, and the lowest of them.
    pub positions: u32,
    pub positions_seen: [u32; POSITIONS_LISTED],
    pub tables: [u64; 2],
    pub table_top: u32,
    pub remake_ns: u64,
    pub stage_ns: [u64; STAGES],
    /// Remakes, slots they made, slots of them the program names.
    pub remakes: [u64; 3],
    /// Nanoseconds and entries of the tables read in place (timed with `VICTORY_REMAKE_PROFILE=1`).
    pub in_place: [u64; 2],
}

/// See [`Usage::remake`].
pub(crate) struct Remake<'a> {
    usage: &'a Usage,
    begun: std::time::Instant,
    last: std::time::Instant,
}

impl Remake<'_> {
    /// The time since the guard began or the last mark was `stage`'s.
    pub(crate) fn mark(&mut self, stage: Stage) {
        let now = std::time::Instant::now();
        self.usage.stage_ns[stage as usize]
            .fetch_add(now.duration_since(self.last).as_nanos() as u64, Relaxed);
        self.last = now;
    }

    /// The table made `slots` slots, `named` of them the program's.
    pub(crate) fn made(&self, slots: u32, named: u32) {
        self.usage.remakes[0].fetch_add(1, Relaxed);
        self.usage.remakes[1].fetch_add(u64::from(slots), Relaxed);
        self.usage.remakes[2].fetch_add(u64::from(named), Relaxed);
    }
}

impl Drop for Remake<'_> {
    fn drop(&mut self) {
        self.usage
            .remake_ns
            .fetch_add(self.begun.elapsed().as_nanos() as u64, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The highest slot, the blocks touched and those from the host's slots
    /// on are counted whichever way a record came, and each block once.
    #[test]
    fn blocks_and_the_highest_slot_are_counted() {
        let u = Usage::new();
        assert!(!u.numbers(745_023).seen);
        u.written(10, 745_023);
        u.written(11, 745_023);
        u.written(BLOCK - 1, 745_023);
        u.found(3 * BLOCK);
        let n = u.numbers(745_023);
        assert!(n.seen);
        assert_eq!(
            (n.top, n.blocks, n.blocks_past, n.api),
            (3 * BLOCK, 2, 0, [3, 0])
        );
        // Past the host's slots: by a call, and as bytes.
        u.written(1_100_000, 745_023);
        u.found_past(1_100_001);
        u.found_past(1_245_183);
        let n = u.numbers(745_023);
        assert_eq!(n.top, 1_245_183);
        assert_eq!(n.api, [3, 1]);
        assert_eq!(n.bytes_past, 2);
        assert_eq!(n.blocks, 4);
        assert_eq!(
            n.blocks_past, 2,
            "blocks 268 and 303 lie past block 181, where the host's slots end"
        );
        assert_eq!(1_100_000 / BLOCK, 268);
        assert_eq!(1_245_183 / BLOCK, 303);
    }

    /// The highest slot a call wrote is kept apart from the bytes found, and
    /// the positions inside a block of the bytes past the host's slots are
    /// counted once each and listed lowest first.
    #[test]
    fn the_highest_call_and_the_positions_past_the_host_are_kept() {
        let u = Usage::new();
        let host = 745_023;
        u.written(700_000, host);
        u.written(741_277, host);
        u.written(5, host);
        // Bytes found are not calls.
        u.found_past(1_200_000 + 100);
        let n = u.numbers(host);
        assert_eq!(n.api_top, 741_277);
        assert_eq!(i64::from(host) - i64::from(n.api_top) - 1, 3_745);
        assert_eq!((n.positions, n.positions_seen[0]), (1, 1_200_100 % BLOCK));
        // The ring: the same few positions in many blocks, many times.
        for block in 190..300u32 {
            for at in [3862u32, 3994, 3995, 3996, 3997] {
                for _ in 0..3 {
                    u.found_past(block * BLOCK + at);
                }
            }
        }
        let n = u.numbers(host);
        assert_eq!(n.positions, 6, "five ring positions and the one before");
        let seen = n.positions_seen;
        assert_eq!(seen.iter().take_while(|&&p| p != u32::MAX).count(), 6);
        // Lowest first; the odd one (1,200,100 modulo 4,096) is the highest.
        assert_eq!(1_200_100 % BLOCK, 4068);
        assert_eq!(&seen[..6], &[3862, 3994, 3995, 3996, 3997, 4068]);
        assert_eq!(n.api_top, 741_277, "found bytes never move the call top");
        // More than the list holds: the lowest are listed, all are counted.
        for at in 0..20u32 {
            u.found_past(300_000 + at);
        }
        let n = u.numbers(host);
        assert!(n.positions >= 6 + 19, "{}", n.positions);
        assert!(n.positions_seen.iter().all(|&p| p != u32::MAX));
        assert!(
            n.positions_seen.windows(2).all(|w| w[0] < w[1]),
            "lowest first"
        );
        assert_eq!(
            listed(&[
                3,
                9,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX
            ]),
            "3, 9"
        );
        assert_eq!(listed(&[u32::MAX; POSITIONS_LISTED]), "none");
    }

    /// The time of making tables afresh adds up from guards, nested or on
    /// other threads, and nothing is counted without one.
    #[test]
    fn the_time_of_making_tables_afresh_adds_up() {
        let u = Usage::new();
        assert_eq!(u.numbers(0).remake_ns, 0);
        {
            let _a = u.remake();
            let _b = u.remake();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let first = u.numbers(0).remake_ns;
        assert!(first >= 4_000_000, "two guards of 2 ms: {first}");
        std::thread::scope(|s| {
            s.spawn(|| {
                let _c = u.remake();
                std::thread::sleep(std::time::Duration::from_millis(1));
            });
        });
        assert!(u.numbers(0).remake_ns >= first + 1_000_000);
    }

    /// The marks split a guard's time by stage, the entries are counted once a table, and the total stays the guard's.
    #[test]
    fn a_remake_is_split_by_stage() {
        let u = Usage::new();
        {
            let mut r = u.remake();
            std::thread::sleep(std::time::Duration::from_millis(2));
            r.mark(Stage::Key);
            std::thread::sleep(std::time::Duration::from_millis(3));
            r.mark(Stage::Fill);
            r.made(8, 5);
        }
        {
            let mut r = u.remake();
            r.mark(Stage::Hit);
            r.made(4, 4);
        }
        let n = u.numbers(0);
        assert!(n.stage_ns[Stage::Key as usize] >= 2_000_000);
        assert!(n.stage_ns[Stage::Fill as usize] >= 3_000_000);
        assert_eq!(n.stage_ns[Stage::Alloc as usize], 0);
        assert!(
            n.remake_ns >= n.stage_ns.iter().sum::<u64>() - 1_000_000,
            "the total holds every stage"
        );
        assert_eq!(n.remakes, [2, 12, 9]);
    }

    /// Blocks are counted from the block the host's slots end in: a block
    /// below it is not past, whatever word of the bitmap it is in.
    #[test]
    fn past_blocks_are_counted_across_words_of_the_bitmap() {
        let u = Usage::new();
        for block in [0u32, 63, 64, 65, 127, 128, 300] {
            u.found(block * BLOCK + 5);
        }
        assert_eq!(u.numbers(0).blocks_past, 7);
        assert_eq!(u.numbers(64 * BLOCK).blocks_past, 5, "from block 64 on");
        assert_eq!(u.numbers(64 * BLOCK + 1).blocks_past, 5);
        assert_eq!(u.numbers(65 * BLOCK).blocks_past, 4);
        assert_eq!(u.numbers(128 * BLOCK).blocks_past, 2);
        assert_eq!(u.numbers(301 * BLOCK).blocks_past, 0);
        assert_eq!(u.numbers(10_000_000).blocks_past, 0);
        // Slots past what the bitmap covers are still the highest seen.
        u.found(3_000_000);
        assert_eq!(u.numbers(0).top, 3_000_000);
        assert_eq!(u.numbers(0).blocks, 7);
    }

    /// Tables are counted by how they are read, and the highest entry kept.
    #[test]
    fn tables_are_counted_by_how_they_are_read() {
        let u = Usage::new();
        u.table(1_200_000, true);
        u.table(5, true);
        for _ in 0..BATCH + 3 {
            u.table(100, false);
        }
        let n = u.numbers(745_023);
        // (A batch of this thread's counts that another test left may fall
        // in too, so the number is one batch or two.)
        assert!(
            (u64::from(BATCH)..=2 * u64::from(BATCH)).contains(&n.tables[0]),
            "{n:?}"
        );
        assert_eq!((n.tables[1], n.table_top), (2, 1_200_000));
    }
}

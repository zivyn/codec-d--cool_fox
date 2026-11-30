//! The tables of calls served from persistent runs, the host's side (`VICTORY_BINDLESS_RUNS`; `descriptor/runs.rs` has the
//! runs, what they stand for and why they are safe).
//!
//! A table the host makes afresh for a call (`State::tables`: it holds a constant buffer, or reaches past the host's slots)
//! is, when every entry of it is a view of the shared store (`VICTORY_BINDLESS`), a run kept for good in the block of
//! slots the heap sets aside for runs, and found again by the records of its entries: the first list that needs it makes
//! it (the same fill as before, into the run's slots), and every list after it copies nothing. The list still brings up to
//! date what the draw reads (`readable`, once for each table it reads), which is what a table found made before in the same
//! list does.
//!
//! - `VICTORY_BINDLESS_RUNS=1|2`: tables with no constant buffer (no translation change: the root dword is the run).
//! - `VICTORY_BINDLESS_RUNS=3|4`: also tables with constant buffers, for programs translated with
//!   `VICTORY_TABLE_OVERLAY=1` (a translation switch, part of the shader cache's key): the run holds the other entries and
//!   its slots at the constant buffers are null; the call's constant buffers are a **delta table** made in dynamic slots
//!   of the list (`overlay_words`: the delta's first slot and the mask of the entries it holds, which the translated
//!   shader reads, `draw/overlay.rs`), and made once for a table found again in the list, as the table was.
//! - `=2|4`: a run found is also compared with the views made again (`RunParts::same_as_new`).

use std::sync::Arc;

use super::*;
use crate::descriptor::host::{HostHeap, PersistRun};
use crate::descriptor::ring;
use crate::descriptor::runs as store;

/// The bit that marks, in the slot count of a run's key, a run whose constant buffers are left to a delta table.
const DELTA_KEY: u32 = 1 << 31;

/// What lets a group's fresh table be served from a run.
pub(super) struct Eligible<'a> {
    pub arena: &'a Arc<store::Arena>,
    /// The descriptor numbers of the named constant buffers, ascending: the delta table's entries (none for a table with no
    /// constant buffer).
    pub cbvs: Vec<u32>,
    /// Whether a run found or made is compared with views made again.
    pub compare: bool,
}

/// Whether the group's table of `n` slots (the call's `selected` entries picked by an index, the program's windows `skip`)
/// is served from a run, and how.
pub(super) fn eligible<'a>(
    group: &TableGroup,
    host: &'a HostHeap,
    n: u32,
    selected: &[u32],
    skip: &[u32],
    title_first: Option<u32>,
) -> Option<Eligible<'a>> {
    let mode = crate::descriptor::persist::runs_mode();
    if mode == 0 || crate::descriptor::persist::mode() == 0 || !crate::descriptor::host::list_views() {
        return None;
    }
    // (Counted by why a table is left plain: the share of each is what a next stage may go after.)
    if title_first.is_some() {
        store::count(store::WITHIN, 1);
        return None;
    }
    if n > store::MAX_N {
        store::count(store::LONG, 1);
        return None;
    }
    if !selected.is_empty() || !group.indexed.is_empty() || !skip.is_empty() || remake_named() != 0 || (group.sparse && sparse::on()) {
        store::count(store::OTHER, 1);
        return None;
    }
    let mut cbvs = Vec::new();
    if group.has_cbv {
        // The translated shader reads an entry of a 32-bit mask at the delta's slot: only for a program that has the words.
        if mode < 3 || !group.overlay || !group.by_descriptor.last().is_some_and(|d| d.0 < 32) {
            store::count(store::NO_WORDS, 1);
            return None;
        }
        cbvs = cbvs_of(group);
    }
    let arena = host.run_arena()?;
    Some(Eligible { arena, cbvs, compare: matches!(mode, 2 | 4) })
}

/// The descriptor numbers of the constant buffers the group names, ascending.
fn cbvs_of(group: &TableGroup) -> Vec<u32> {
    let mut cbvs: Vec<u32> = group.by_descriptor.iter().filter(|d| group.entries[d.1].kind == ResourceType::Cbv).map(|d| d.0).collect();
    cbvs.sort_unstable();
    cbvs.dedup();
    cbvs
}

/// A hash of the records of the `n` slots of the table at `table`, with those at `blank` (ascending) taken as empty: the
/// part of a table a run stands for when its constant buffers are in the delta.
///
/// # Safety
/// The `n` records are readable.
unsafe fn base_hash(table: u64, n: u32, blank: &[u32], lanes: bool) -> u64 {
    let record = |k: u32| -> [u32; 3] {
        if blank.binary_search(&k).is_ok() {
            [0; 3]
        } else {
            // SAFETY: as the caller says.
            unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
        }
    };
    if lanes {
        RecordHash::lanes(n, record)
    } else {
        let mut h = RecordHash::default();
        for k in 0..n {
            h.add(record(k));
        }
        h.0
    }
}

/// What a run is found by, for the table at `table` of `n` slots whose records hash to `records` (all of them; the ones at
/// the constant buffers are left out when they are the delta's).
pub(super) fn key_of(host: &HostHeap, table: u64, n: u32, e: &Eligible, records: u64, lanes: bool) -> store::Key {
    let host_id = std::ptr::from_ref(host) as usize;
    if e.cbvs.is_empty() {
        return (host_id, n, records);
    }
    // SAFETY: the `n` records of the table are readable (the key of the table was made from them).
    (host_id, n | DELTA_KEY, unsafe { base_hash(table, n, &e.cbvs, lanes) })
}

impl State {
    /// The run found for `key` that stands for the table at `table`, taken for this list: its first slot. A run that does
    /// not hold is dropped.
    pub(super) fn run_found(&mut self, e: &Eligible, key: &store::Key, table: u64) -> Option<u32> {
        let runs = crate::descriptor::host::runs();
        let now = crate::host::coarse_ms();
        runs.tick(now);
        let run = runs.find(key, now)?;
        let parts = run.parts.as_ref();
        let mut holds = run.is_of(e.arena) && parts.is_some_and(|p| p.holds(table, &run));
        if holds && e.compare {
            store::count(store::COMPARED, 1);
            holds = parts.is_some_and(|p| p.same_as_new());
            if !holds {
                store::count(store::DIFFERING, 1);
            }
        }
        if !holds {
            runs.remove_if(key, &run);
            store::count(store::STALE, 1);
            return None;
        }
        store::count(store::HIT, 1);
        let first = run.first();
        self.runs.push(run);
        Some(first)
    }

    /// The run just made in the slots from `at` (`n` of them, the table at `table` made into them by recording `recording`)
    /// is kept for the lists to come when every slot of it is a view of the store; either way the list holds it until it has
    /// run, which is when the slots are given back.
    pub(super) fn run_made(&mut self, e: &Eligible, key: Option<store::Key>, at: u32, n: u32, table: u64, recording: u64, delta: &[u32]) {
        let parts = crate::descriptor::host::run_parts(recording, table, n, delta, e.compare);
        let kept = parts.is_some();
        let run = Arc::new(PersistRun::new(e.arena.clone(), at, n, parts));
        match key {
            Some(key) if kept => {
                if crate::descriptor::host::runs().publish(key, &run, crate::host::coarse_ms()) {
                    store::count(store::BUILT, 1);
                }
            }
            _ => store::count(store::UNKEPT, 1),
        }
        self.runs.push(run);
    }

    /// What the call's user data says of the table `first` is (made, or found made, in this list under `key`): the dword of
    /// the table, with the delta table's words noted when it is a run whose constant buffers the call supplies. `u32::MAX`:
    /// no room for the delta (the draw must not run).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_word(
        &mut self,
        list: &HostList,
        host: &HostHeap,
        heap: &'static crate::descriptor::Heap,
        group: &TableGroup,
        table: u64,
        key: &(u64, u32, u64),
        first: u32,
        dense: bool,
    ) -> u32 {
        let Some(made) = self.fresh_tables.get(key) else {
            return first * 32;
        };
        let (based, known) = (made.based, made.delta);
        if !based {
            return first * 32;
        }
        let (delta, mask) = match known {
            Some(d) => d,
            None => {
                let cbvs = cbvs_of(group);
                let Some(d) = self.run_delta(list, host, heap, group, table, &cbvs, dense) else {
                    return u32::MAX;
                };
                if let Some(made) = self.fresh_tables.get_mut(key) {
                    made.delta = Some(d);
                }
                d
            }
        };
        self.overlay_words.push((group.slot, delta, mask));
        first * 32
    }

    /// This recording's number (it has none until a table is made).
    pub(super) fn recording_id(&mut self) -> u64 {
        if self.recording == 0 {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        self.recording
    }

    /// The delta table of a call whose table is served from a run with its constant buffers (`cbvs`) left out: its first
    /// slot and the mask of the entries it holds, from a call slot of the constant buffer ring when
    /// `VICTORY_BINDLESS_CBV` is on and the call fits one, else made in dynamic slots of the list. `None`: no dynamic slots
    /// for it (the draw must not run).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_delta(
        &mut self,
        list: &HostList,
        host: &HostHeap,
        heap: &'static crate::descriptor::Heap,
        group: &TableGroup,
        table: u64,
        cbvs: &[u32],
        dense: bool,
    ) -> Option<(u32, u32)> {
        let started = std::time::Instant::now();
        let done = match self.ring_delta(list, host, table, cbvs) {
            Some(done) => Some(done),
            None => {
                ring::count(ring::PLAIN, 1);
                self.run_delta_plain(list, host, heap, group, table, cbvs, dense)
            }
        };
        ring::count(ring::NS, started.elapsed().as_nanos() as u64);
        done
    }

    /// The delta table of a call from a call slot of the constant buffer ring (`descriptor/ring.rs`): the call's constant
    /// buffers are filled at the list's submission into the slices of persistent descriptors that were made once, so no
    /// descriptor is made or copied and no dynamic slot is taken. `None`: the call does not fit (the caller makes the delta
    /// table as before, and the count says why).
    fn ring_delta(&mut self, list: &HostList, host: &HostHeap, table: u64, cbvs: &[u32]) -> Option<(u32, u32)> {
        use crate::descriptor::View;
        if !ring::on() {
            return None;
        }
        // (A list with placed copies may have the bytes of a constant buffer on the card, not in title memory.)
        if list.has_placed_copies() {
            ring::count(ring::PLACED, 1);
            return None;
        }
        let d = cbvs.len();
        if d == 0 || d > ring::MAX_ENTRIES {
            ring::count(ring::BIG, 1);
            return None;
        }
        let Some(ring_of) = host.ring() else {
            ring::count(ring::NO_REGION, 1);
            return None;
        };
        let mut sizes = [0u32; ring::MAX_ENTRIES];
        let mut from = [0usize; ring::MAX_ENTRIES];
        for (r, &k) in cbvs.iter().enumerate() {
            match crate::descriptor::view(table + u64::from(k) * 32) {
                Some(View::Constant(address, size)) if ring::rounded(size).is_some() => {
                    sizes[r] = size;
                    from[r] = address as usize;
                }
                Some(View::Constant(..)) => {
                    ring::count(ring::BIG, 1);
                    return None;
                }
                _ => {
                    ring::count(ring::NOT_CONSTANT, 1);
                    return None;
                }
            }
        }
        let lease = match ring_of.pool.take(&sizes[..d], |layout, n| ring::grow(host, ring_of, layout, n)) {
            Ok(lease) => lease,
            Err(ring::Refused::Big) => {
                ring::count(ring::BIG, 1);
                return None;
            }
            Err(ring::Refused::NoRoom) => {
                ring::count(ring::NO_ROOM, 1);
                return None;
            }
        };
        let mut bytes = 0u64;
        for r in 0..d {
            list.defer_fill(lease.dst(r), from[r] as *const u8, sizes[r] as usize);
            bytes += u64::from(sizes[r]);
        }
        ring::count(ring::BYTES, bytes);
        let first = lease.first();
        list.hold_ring(lease);
        let mask = cbvs.iter().fold(0u32, |m, &k| m | (1 << k));
        Some((first, mask))
    }

    /// [`State::run_delta`] made as before: the call's constant buffers in dynamic slots of the list.
    #[allow(clippy::too_many_arguments)]
    fn run_delta_plain(
        &mut self,
        list: &HostList,
        host: &HostHeap,
        heap: &'static crate::descriptor::Heap,
        group: &TableGroup,
        table: u64,
        cbvs: &[u32],
        dense: bool,
    ) -> Option<(u32, u32)> {
        let d = cbvs.len() as u32;
        let first = host.dynamic(d).or_else(|| {
            crate::host::settle_for_fence();
            host.dynamic(d)
        })?;
        self.dynamic.push((std::ptr::from_ref(heap) as usize, first, d));
        let recording = self.recording_id();
        let fill = overlay::Fill {
            list,
            host,
            heap,
            group,
            table,
            title_first: None,
            recording,
            list_views: crate::descriptor::host::list_views(),
            skip: &[],
            selected: &[],
            dense,
        };
        let mut mask = 0u32;
        for (rank, &k) in cbvs.iter().enumerate() {
            overlay::fill_entry(&fill, k, first + rank as u32);
            mask |= 1 << k;
        }
        store::count(store::DELTAS, 1);
        Some((first, mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_hash_leaves_out_the_constant_buffers_and_nothing_else() {
        // Eight 32-byte slots, the records' three words at the start of each.
        let mut a = [0u32; 8 * 8];
        for (k, slot) in a.chunks_mut(8).enumerate() {
            slot[..3].copy_from_slice(&[0x5eed, k as u32 + 1, 7]);
        }
        let mut b = a;
        // The constant buffers (entries 1 and 4) are others in b.
        b[8 + 1] = 99;
        b[4 * 8 + 2] = 98;
        let (ta, tb) = (a.as_ptr() as u64, b.as_ptr() as u64);
        for lanes in [false, true] {
            // SAFETY: the 8 records of each array.
            let (ha, hb, hfull_a, hfull_b) = unsafe {
                (base_hash(ta, 8, &[1, 4], lanes), base_hash(tb, 8, &[1, 4], lanes), base_hash(ta, 8, &[], lanes), base_hash(tb, 8, &[], lanes))
            };
            assert_eq!(ha, hb, "lanes {lanes}: the delta's entries are in the hash");
            assert_ne!(hfull_a, hfull_b, "lanes {lanes}");
            // Another entry of the table changes it.
            let mut c = a;
            c[2 * 8 + 1] = 5;
            // SAFETY: as above.
            let hc = unsafe { base_hash(c.as_ptr() as u64, 8, &[1, 4], lanes) };
            assert_ne!(ha, hc, "lanes {lanes}: an entry of the run is not in the hash");
            // The table's own address is no part of it.
            let moved = a;
            // SAFETY: as above.
            assert_eq!(ha, unsafe { base_hash(moved.as_ptr() as u64, 8, &[1, 4], lanes) });
        }
    }
}

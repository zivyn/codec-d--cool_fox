//! Overlay tables, the host's side (`VICTORY_OVERLAY_HOST=1`; the shaders' side is
//! `victory_shader::emit::USER_TABLE_OVERLAY`, `lower/overlay.rs`).
//!
//! The title binds a descriptor table to each object and the host made it anew for each call (`State::tables`):
//! a run of dynamic heap slots, and for each entry a descriptor copy and a keep. Of the entries of a table 79 % of the
//! SRVs, 85 % of the constant buffers and all the samplers are the same record as in the previous call of the
//! program (ind3.md). For a table group of a program translated with the overlay (it has the user-data words
//! `USER_TABLE_OVERLAY`), the list keeps a **base table** for the group, made once as a plain table with all its
//! entries, and for each later call only compares the records of the entries the program names with the base's:
//!
//! - an entry whose record is the base's is read at the base table's slot: nothing is made, and what `readable`
//!   asks of it is asked at most once for each state of the list ([`Entry::ready`], as `Listed::ready` does for the
//!   record);
//! - the entries that differ are made into consecutive dynamic slots, the **delta table**, in the order of their
//!   entries; the two user-data words of the group say where it begins and which entries are in it, and the
//!   shader reads an entry of the mask at the delta's slot plus the entries of the mask before it.
//!
//! A call that differs from the base in more than half its entries makes a table as before and is the group's new
//! base (a list is a run of objects that mostly share materials: the base follows it). A call of a group that has
//! no base, a program that was not translated with the overlay, or a host without the switch, gets mask 0, and a
//! shader that reads that reads the table at its own slots, which is what it did.
//!
//! The base and the delta tables live in the list's dynamic slots (`State::dynamic`), given back with the others when
//! the list has run; the bases are forgotten then (`State::tables_done`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;
use crate::descriptor::host::HostHeap;
use crate::host::gens::{Stamp, Use};

/// Whether the host serves overlays (`VICTORY_OVERLAY_HOST=1`; the A/B flips it).
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_OVERLAY_HOST")
}

/// Since the last line: calls served from a base (with or without a delta table), bases made, calls that differed
/// too much to be served (they made a plain table and a new base), table entries compared, found the base's own,
/// made in delta tables, delta slots taken, calls with no room for the delta.
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The line of what the overlays came to, per frame.
pub(crate) fn line(frames: f64) {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if c.iter().sum::<u64>() == 0 || frames <= 0.0 {
        return;
    }
    let per = |v: u64| v as f64 / frames;
    let calls = c[0].max(1) as f64;
    tracing::info!(
        "overlay tables per frame (VICTORY_OVERLAY_HOST): {:.0} calls served from a base ({:.1} entries of {:.1} compared were the base's, {:.1} slots in delta tables a call), {:.0} bases made, {:.0} calls too different (made plain, new base), {:.0} with no room for the delta",
        per(c[0]),
        c[4] as f64 / calls,
        c[3] as f64 / calls,
        c[6] as f64 / calls,
        per(c[1]),
        per(c[2]),
        per(c[7]),
    );
}

/// What a table group's entry was in the base: its record, when its views were last brought up to date.
pub(super) struct Entry {
    /// The entry's number in the table (`table_offset_dwords / 8`).
    pub k: u32,
    /// The title's record of the descriptor when the base was made (None: no view's record).
    pub record: Option<[u32; 3]>,
    /// The list's clocks ([`crate::host::gens`]) and the depth target tested then, and whether the view was of that
    /// target: what `readable` need not be asked again for an SRV.
    pub ready: (Stamp, usize, bool),
    /// Whether the view is a texture's (known once it was looked at).
    pub texture: Option<bool>,
}

/// A table group's base table in a list.
pub(super) struct Base {
    /// The title's view heap it was made in, and the first of its `n` dynamic slots.
    pub heap: usize,
    pub first: u32,
    pub n: u32,
    /// How many of its entries were made as windows only (`VICTORY_BINDLESS_HOST=2`): a call at another level
    /// reads views the base left unmade.
    pub skipped: usize,
    /// The entries the program names, by number.
    pub entries: Vec<Entry>,
}

impl Base {
    /// Whether this base is for the group `ks` (the entries' numbers) of `n` slots made in `heap`.
    pub(super) fn fits(&self, heap: usize, n: u32, skipped: usize, ks: impl ExactSizeIterator<Item = u32>) -> bool {
        self.heap == heap
            && self.n == n
            && self.skipped == skipped
            && self.entries.len() == ks.len()
            && self.entries.iter().zip(ks).all(|(e, k)| e.k == k)
    }
}

/// The most entries a call may differ in to be served from a base: more than half is as dear as a table of its
/// own, and its own table is the better base.
pub(super) fn most(entries: usize) -> usize {
    entries / 2
}

/// How `records` (the call's, in the order of the base's entries) differ from the base's: the mask of the entries
/// that differ (bit `k` for the table's entry `k`), and how many. None: more than `most`.
pub(super) fn diff(base: &Base, records: &[Option<[u32; 3]>], most: usize) -> Option<(u32, u32)> {
    let (mut mask, mut count) = (0u32, 0u32);
    for (e, r) in base.entries.iter().zip(records) {
        if e.record != *r {
            mask |= 1 << e.k;
            count += 1;
            if count as usize > most {
                return None;
            }
        }
    }
    Some((mask, count))
}

/// The slot entry `k` is read at (what the translated shader computes, `lower/overlay.rs`): the delta's slot plus
/// the entries of the mask before it when it is in the mask, else its own.
#[cfg(test)]
pub(super) fn slot_of(k: u32, table: u32, delta: u32, mask: u32) -> u32 {
    if mask >> k & 1 != 0 {
        delta + (mask & ((1u32 << k) - 1)).count_ones()
    } else {
        table + k
    }
}

/// What one table entry is made from.
pub(super) struct Fill<'a> {
    pub list: &'a HostList,
    pub host: &'a HostHeap,
    pub heap: &'a crate::descriptor::Heap,
    pub group: &'a TableGroup,
    pub table: u64,
    pub title_first: Option<u32>,
    pub recording: u64,
    pub list_views: bool,
    /// The entries the program's windows read alone, ascending.
    pub skip: &'a [u32],
    /// Entries a shader picks by an index (they have no declaration), ascending.
    pub selected: &'a [u32],
    /// `VICTORY_PLAN_DENSE` as the call read it (`TableGroup::entry_by`).
    pub dense: bool,
}

/// Makes the heap slot `index` the view of entry `k` of the table, and brings what it names up to date
/// (`readable`): the body of `State::tables`' loop, which the delta tables run for their entries too.
pub(super) fn fill_entry(f: &Fill, k: u32, index: u32) {
    let _time = crate::opcost::time(crate::opcost::Op::Fill);
    let &Fill { list, host, heap, group, table, title_first, recording, list_views, skip, selected, dense } = f;
    let slot = group.slot;
    // A view this list has made before: its descriptor copied,
    // and nothing more if nothing changed in the list since.
    if list_views
        && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
        && let Some(mut listed) = host.make_listed(recording, words, index, skip.binary_search(&k).is_ok())
    {
        let kind = group
            .entry_by(k, dense)
            .map(|u| u.kind)
            .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
        let was = (listed.ready, listed.tabled);
        if let Some(kind) = kind {
            let tested = TESTED_DEPTH.get();
            if kind == ResourceType::Srv && listed.ready.1 == tested.0 && super::ready::holds(list, &listed.ready.0, Use::Listed) {
                if listed.ready.2 {
                    TESTED_DEPTH.set((tested.0, true));
                }
            } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                let _ = crate::residency::take_staging_deferred();
                TESTED_DEPTH.set((tested.0, false));
                readable(list, kind, &view, group.entry_by(k, dense));
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                    listed.ready = (super::ready::stamp_of(list, &view), tested.0, depth);
                }
            }
        }
        if let Some(title) = title_first
            && listed.texture
            && listed.tabled != Some((title + k, kind.is_some()))
        {
            listed.tabled = Some((title + k, kind.is_some()));
            host.texture_slot_tabled(title + k, kind.is_some());
            if kind.is_some() {
                host.mirror_after(list, title + k, table + u64::from(k) * 32);
            }
        }
        if was != (listed.ready, listed.tabled) {
            crate::descriptor::host::note_listed(recording, words, listed);
        }
        return;
    }
    let used = group.entry_by(k, dense);
    match crate::descriptor::view(table + u64::from(k) * 32) {
        Some(View::Constant(address, size)) => {
            if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                host.constant_at(index, &buffer, gpu, size);
                return;
            }
            let scratch = {
                let _time = crate::opcost::time(crate::opcost::Op::Scratch);
                list.scratch_held(u64::from(size))
            };
            let Some((buffer, gpu, to)) = scratch else {
                host.make_null(index);
                return;
            };
            let slot = (std::ptr::from_ref(heap) as usize, index);
            list.defer_constants(to, address as *const u8, size as usize, slot);
            host.constant_at(index, &buffer, gpu, size);
        }
        Some(view) => {
            host.make_at(index, &view);
            let kind = used.map(|u| u.kind).or_else(|| {
                selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
            });
            if let Some(kind) = kind {
                readable(list, kind, &view, used);
            }
            // The title's slot is a table's: out of the queue
            // of textures picked by index if the draw read it
            // (its texture is up to date now), and made in
            // place as the texture pass would have made it,
            // for a shader that picks it by index all the same.
            if let Some(title) = title_first
                && crate::descriptor::host::is_texture_view(&view)
            {
                host.texture_slot_tabled(title + k, kind.is_some());
                if kind.is_some() {
                    host.mirror_after(list, title + k, table + u64::from(k) * 32);
                }
            }
        }
        None => {
            host.make_null(index);
            if used.is_some() {
                once!(slot, "a table entry without a view");
            }
        }
    }
}

/// How a table group of a call was served.
pub(super) enum Served {
    /// Not served: the call makes a plain table (which becomes the group's base).
    No,
    /// Served: the base table's first slot (the delta words are in `State::overlay_words`).
    Base(u32),
    /// The delta table found no free slots: the draw must not run.
    NoRoom,
}

impl State {
    /// A user-data word of the overlaid group of root parameter `slot` the last [`State::tables`] served: the delta's
    /// first slot (`which` 0) or the mask (1). 0 for a group it did not serve.
    pub(super) fn overlay_word(&self, slot: u8, which: u32) -> u32 {
        match self.overlay_words.iter().find(|w| w.0 == slot) {
            Some(&(_, delta, mask)) => {
                if which == 0 {
                    delta
                } else {
                    mask
                }
            }
            None => 0,
        }
    }

    /// Serves the group's call from its base, if the list has one that fits: the entries that differ are made in a
    /// delta table. `table` is the call's table in the title's heap, `n` its slots, `skip` the group's windows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn overlay_serve(
        &mut self,
        list: &HostList,
        group: &TableGroup,
        heap: &'static crate::descriptor::Heap,
        host: &HostHeap,
        table: u64,
        n: u32,
        skip: &[u32],
    ) -> Served {
        let key = std::ptr::from_ref(group) as usize;
        let heap_id = std::ptr::from_ref(heap) as usize;
        let filtering = self.filter_mode() == 1;
        let dense = super::plan_dense();
        let recording = self.recording;
        let Some(base) = self.overlays.get_mut(&key) else {
            return Served::No;
        };
        if recording == 0 || !base.fits(heap_id, n, skip.len(), group.by_descriptor.iter().map(|d| d.0)) {
            return Served::No;
        }
        let m = base.entries.len();
        let mut records = [None; 32];
        let Some(records) = records.get_mut(..m) else {
            return Served::No;
        };
        for (r, e) in records.iter_mut().zip(&base.entries) {
            *r = crate::descriptor::record_at(table + u64::from(e.k) * 32);
        }
        let Some((mask, d)) = diff(base, records, most(m)) else {
            COUNTS[2].fetch_add(1, Relaxed);
            return Served::No;
        };
        // The title's own slots of this table: what the draw reads of them it brings up to date here.
        let title_first = heap.index(table).filter(|first| first + n <= host.count());
        if let Some(title) = title_first {
            for k in (0..n).filter(|&k| n <= 64 || group.entry_by(k, dense).is_some()) {
                host.slot_tabled(title + k);
            }
        }
        // The delta table.
        let mut delta = 0;
        if d > 0 {
            let Some(first) = host.dynamic(d).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(d)
            }) else {
                COUNTS[7].fetch_add(1, Relaxed);
                return Served::NoRoom;
            };
            delta = first;
            self.dynamic.push((heap_id, first, d));
        }
        let fill = Fill {
            list,
            host,
            heap,
            group,
            table,
            title_first,
            recording,
            list_views: crate::descriptor::host::list_views(),
            skip,
            selected: &[],
            dense,
        };
        crate::descriptor::host::copies_hold(filtering);
        let mut rank = 0;
        for (e, r) in base.entries.iter_mut().zip(records.iter()) {
            let handle = table + u64::from(e.k) * 32;
            if mask >> e.k & 1 != 0 {
                // Its own record: made in the delta table, and brought up to date as a plain table's entry is.
                fill_entry(&fill, e.k, delta + rank);
                rank += 1;
                continue;
            }
            // The base's: made, and brought up to date again only if the list changed since it was.
            let Some(kind) = group.entry_by(e.k, dense).map(|u| u.kind) else {
                continue;
            };
            let tested = TESTED_DEPTH.get();
            if kind == ResourceType::Srv && e.ready.1 == tested.0 && super::ready::holds(list, &e.ready.0, Use::Overlay) {
                if e.ready.2 {
                    TESTED_DEPTH.set((tested.0, true));
                }
            } else {
                let view = r
                    .and_then(|words| crate::descriptor::host::listed_view(recording, words))
                    .or_else(|| crate::descriptor::view(handle));
                // (A constant buffer's view has nothing to bring up to date: a plain table only copies its data.)
                if let Some(view) = view
                    && !matches!(view, View::Constant(..))
                {
                    let _ = crate::residency::take_staging_deferred();
                    TESTED_DEPTH.set((tested.0, false));
                    readable(list, kind, &view, group.entry_by(e.k, dense));
                    let depth = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((tested.0, tested.1 || depth));
                    if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                        e.ready = (super::ready::stamp_of(list, &view), tested.0, depth);
                    }
                    e.texture = Some(crate::descriptor::host::is_texture_view(&view));
                }
            }
            // The title's slot is a table's: a texture it names is made in place as the texture pass would have.
            if let Some(title) = title_first
                && e.texture == Some(true)
            {
                host.texture_slot_tabled(title + e.k, true);
                host.mirror_after(list, title + e.k, handle);
            }
        }
        crate::descriptor::host::copies_flush();
        crate::descriptor::host::copies_hold(false);
        self.overlay_words.push((group.slot, delta, mask));
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(m as u64, Relaxed);
        COUNTS[4].fetch_add(m as u64 - u64::from(d), Relaxed);
        COUNTS[5].fetch_add(u64::from(d), Relaxed);
        COUNTS[6].fetch_add(u64::from(d), Relaxed);
        Served::Base(base.first)
    }

    /// The plain table just made at `first` (`n` slots, for the call whose table is `table`) is the group's base.
    pub(super) fn overlay_register(
        &mut self,
        group: &TableGroup,
        heap: &crate::descriptor::Heap,
        table: u64,
        first: u32,
        n: u32,
        skipped: usize,
    ) {
        let entries: Vec<Entry> = group
            .by_descriptor
            .iter()
            .map(|d| Entry {
                k: d.0,
                record: crate::descriptor::record_at(table + u64::from(d.0) * 32),
                ready: (Stamp::NEVER, 0, false),
                texture: None,
            })
            .collect();
        COUNTS[1].fetch_add(1, Relaxed);
        self.overlays.insert(
            std::ptr::from_ref(group) as usize,
            Base { heap: std::ptr::from_ref(heap) as usize, first, n, skipped, entries },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(records: &[(u32, Option<[u32; 3]>)]) -> Base {
        Base {
            heap: 1,
            first: 100,
            n: 32,
            skipped: 0,
            entries: records
                .iter()
                .map(|&(k, record)| Entry { k, record, ready: (Stamp::NEVER, 0, false), texture: None })
                .collect(),
        }
    }

    fn rec(a: u32) -> Option<[u32; 3]> {
        Some([0x5b1d_0001, a, 1])
    }

    #[test]
    fn a_call_that_is_the_base_has_an_empty_delta() {
        let b = base(&[(0, rec(1)), (1, rec(2)), (3, rec(4))]);
        assert_eq!(diff(&b, &[rec(1), rec(2), rec(4)], 3), Some((0, 0)));
    }

    #[test]
    fn the_mask_has_a_bit_for_each_entry_that_differs_by_its_number() {
        let b = base(&[(0, rec(1)), (1, rec(2)), (3, rec(4)), (31, None)]);
        // Entry 1 (another record), 3 (a record of a view where there was none), 31 (a view where there was none).
        assert_eq!(diff(&b, &[rec(1), rec(9), None, rec(7)], 4), Some((1 << 1 | 1 << 3 | 1 << 31, 3)));
        // The same record at entry 3 as in the base is no difference, a record that is no view's is one.
        let b = base(&[(0, rec(1)), (3, rec(4))]);
        assert_eq!(diff(&b, &[rec(1), None], 2), Some((1 << 3, 1)));
        assert_eq!(diff(&b, &[rec(1), rec(4)], 2), Some((0, 0)));
    }

    #[test]
    fn a_call_that_differs_in_more_than_the_limit_is_not_served() {
        let b = base(&[(0, rec(1)), (1, rec(2)), (2, rec(3)), (3, rec(4))]);
        assert_eq!(most(4), 2);
        assert_eq!(diff(&b, &[rec(9), rec(2), rec(3), rec(4)], 2), Some((1, 1)));
        assert_eq!(diff(&b, &[rec(9), rec(8), rec(3), rec(4)], 2), Some((0b11, 2)));
        assert_eq!(diff(&b, &[rec(9), rec(8), rec(7), rec(4)], 2), None);
    }

    #[test]
    fn a_base_fits_only_its_own_group_heap_and_size() {
        let b = base(&[(0, rec(1)), (3, rec(4))]);
        assert!(b.fits(1, 32, 0, [0u32, 3].into_iter()));
        assert!(!b.fits(2, 32, 0, [0u32, 3].into_iter()), "another heap");
        assert!(!b.fits(1, 16, 0, [0u32, 3].into_iter()), "another size");
        assert!(!b.fits(1, 32, 0, [0u32, 2].into_iter()), "another entry");
        assert!(!b.fits(1, 32, 0, [0u32, 3, 4].into_iter()), "another number of entries");
        assert!(!b.fits(1, 32, 1, [0u32, 3].into_iter()), "made at another level of the windows");
    }

    /// The delta table holds the entries of the mask in the order of their numbers, and the rule the shader reads
    /// them by finds each where the host put it, whatever the mask.
    #[test]
    fn the_shaders_rule_finds_each_entry_where_the_host_made_it() {
        // A small generator, so the cases are many and the same on each run.
        let mut x = 0x9e37_79b9u32;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let mask = x & (x.rotate_left(7) | x.rotate_left(19));
            let (table, delta) = (40, 5000);
            // The host's order: entries of the mask, ascending, one slot each from `delta`.
            let mut placed = std::collections::HashMap::new();
            let mut rank = 0;
            for k in 0..32 {
                if mask >> k & 1 != 0 {
                    placed.insert(k, delta + rank);
                    rank += 1;
                }
            }
            for k in 0..32 {
                let want = placed.get(&k).copied().unwrap_or(table + k);
                assert_eq!(slot_of(k, table, delta, mask), want, "mask {mask:#x} entry {k}");
            }
        }
    }
}

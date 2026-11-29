//! Overlay tables (`VICTORY_TABLE_OVERLAY=1`): a table the title binds to an object is read as a persistent
//! base table plus a few entries of its own.
//!
//! The title binds, for each object, a descriptor table of ~14 entries, and 79 % of the SRV entries, 85 % of the
//! constant buffers and every sampler are the same record as in the object before. The host made each object's
//! table anew (a run of heap slots, a descriptor copy and a keep for every entry): the cost of the lists'
//! `bind` (ind3.md). With the switch on, a program reads entry `k` of such a table at
//!
//! ```text
//! mask bit k set   ->  delta_base + popcount(mask & ((1 << k) - 1))
//! mask bit k clear ->  the entry's own slot, as before (table base + k)
//! ```
//!
//! where `delta_base` and `mask` are two dwords of user data the host computes for each such table
//! (`USER_TABLE_OVERLAY`, `USER_TABLE_OVERLAY + 1`, by root parameter): the host keeps a base table for each
//! group of a list (made once, all its entries) and, for each later call, writes only the entries whose record
//! differs from the base's into `popcount(mask)` consecutive slots at `delta_base`. A call the host serves as a
//! plain table has mask 0 and reads exactly what it did: one translation serves the host with the overlay on or off.
//! The three ALU operations are on scalar values, and `k` is a constant of the program: no branch.
//!
//! Only a root parameter whose every access is understood is overlaid (the host decides nothing for a program, it
//! finds the words in the user data): every descriptor of its table is read by an `s_load` at a constant offset
//! (no dynamic index, no waterfall loop, no per-lane fetch), is no sampler, lies in entry 0 to 31 (one mask dword),
//! and is one of the entries the program's resource list names (the host compares exactly those). A program
//! with a spilled user-data table keeps its tables. At most [`MOST`] parameters a program are overlaid, and not
//! past [`USER_LIMIT`] dwords of user data, which the root signature has to hold twice (two stages).
//!
//! The switch is read once, when a program is translated, and is part of the shader cache's key.

use super::super::shader::USER_TABLE_OVERLAY;
use super::*;

#[cfg(test)]
thread_local! {
    /// A test's choice of the switch, for its thread only.
    pub(in crate::emit) static TEST_OVERLAY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether tables are read as overlays (`VICTORY_TABLE_OVERLAY=1`).
pub(in crate::emit) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_OVERLAY.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_OVERLAY").is_some_and(|v| v == "1"))
}

/// Tables a program overlays at most (two user-data dwords each).
const MOST: usize = 2;
/// Dwords of user data a program that overlays may end with (the host root signature holds 64 for all its stages).
const USER_LIMIT: u32 = 24;
/// The entries a mask dword names.
pub const ENTRIES: u32 = 32;

/// What the lowering found of the program's tables.
#[derive(Default)]
pub(super) struct Tables {
    /// The layout parameters read as overlays; `None` until asked.
    params: Option<Vec<usize>>,
}

impl Lower<'_> {
    /// The layout parameters of the program whose tables are overlaid (found once).
    fn overlay_params(&mut self) -> &[usize] {
        if self.overlay.params.is_none() {
            let found = self.overlay_find();
            self.overlay.params = Some(found);
        }
        self.overlay.params.as_deref().unwrap_or(&[])
    }

    /// Every table parameter all of whose accesses an overlay serves.
    fn overlay_find(&self) -> Vec<usize> {
        let native = self.x.native;
        let layout = &native.layout;
        if crate::spill::is_spilled(native) {
            return Vec::new();
        }
        let mut ok: Vec<bool> = layout.iter().map(|p| p.root == RootType::Table).collect();
        let entry_of = |p: usize, k: u32| {
            let rp = &layout[p];
            native
                .used
                .iter()
                .any(|u| u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords / 8 == k)
        };
        // The entries the program's resource list names: all in the mask's range, none a sampler.
        for (p, rp) in layout.iter().enumerate() {
            if !ok[p] {
                continue;
            }
            let mut any = false;
            for u in native.used.iter().filter(|u| u.root == RootType::Table && u.user_data == rp.user_data) {
                any = true;
                if matches!(u.kind, ResourceType::Sampler | ResourceType::Other(_)) || u.table_offset_dwords / 8 >= ENTRIES {
                    ok[p] = false;
                }
            }
            ok[p] &= any;
        }
        // Every access of the parameter's address: a constant offset, no waterfall, no scalar offset register.
        for (site, a) in &self.x.res.scalar {
            if !ok.get(a.param).copied().unwrap_or(false) {
                continue;
            }
            let inst: &Inst = &self.x.p.blocks[site.0].insts[site.1];
            let fine = a.dynamic.is_none()
                && !self.x.res.waterfall.loads.contains(site)
                && inst.name().starts_with("s_load_dword")
                && matches!(&inst.fields, Fields::Smem { soffset: Operand::Scalar { code: NULL, .. }, .. })
                && a.offset >> 5 < ENTRIES
                && entry_of(a.param, a.offset >> 5);
            if !fine {
                ok[a.param] = false;
            }
        }
        // Every descriptor read from it: from a scalar load (not per lane), as a resource, in an entry named.
        for d in &self.x.res.descriptors {
            for leaf in d.source.leaves() {
                match leaf {
                    Source::Loaded { load, first } => {
                        let Some(a) = self.scalar.get(load) else { continue };
                        let Some(good) = ok.get_mut(a.param) else { continue };
                        let k = a.offset.wrapping_add(4 * u32::from(*first)) >> 5;
                        if d.role == Role::Sampler || k >= ENTRIES || !entry_of(a.param, k) {
                            *good = false;
                        }
                    }
                    Source::Fetched { load, .. } => {
                        if let Some(a) = self.scalar.get(load)
                            && let Some(good) = ok.get_mut(a.param)
                        {
                            *good = false;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut found: Vec<usize> = (0..layout.len()).filter(|&p| ok[p]).collect();
        // The ones with most entries to share; the rest keep their tables.
        found.sort_by_key(|&p| {
            std::cmp::Reverse(native.used.iter().filter(|u| u.root == RootType::Table && u.user_data == layout[p].user_data).count())
        });
        found.truncate(MOST);
        // The user data after the program's own dwords and the overlay's two a table (the host words of other
        // switches come after those too: this counts the layout's).
        let own = layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0).saturating_sub(self.user_first());
        while !found.is_empty() && own + 2 * found.len() as u32 + 4 > USER_LIMIT {
            found.pop();
        }
        found.sort_unstable();
        found
    }

    /// The heap slot the descriptor at dword `first` of what the scalar load at `load` reads is in, when the
    /// program reads that table as an overlay: `plain` (the slot at the table's base, [`Lower::heap_index`]) unless the
    /// entry is in the call's delta table. None: not an overlaid table.
    pub(super) fn overlay_index(&mut self, load: Site, first: u8, plain: V) -> Option<V> {
        if !on() {
            return None;
        }
        let a = *self.scalar.get(&load)?;
        if !self.overlay_params().contains(&a.param) {
            return None;
        }
        let slot = self.x.native.layout.get(a.param)?.slot;
        let k = a.offset.wrapping_add(4 * u32::from(first)) >> 5;
        if k >= ENTRIES {
            return None;
        }
        let delta = self.host_word(RootType::Other(USER_TABLE_OVERLAY), slot, 0);
        let mask = self.host_word(RootType::Other(USER_TABLE_OVERLAY + 1), slot, 0);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        let bit = self.s.m.i32(1u32 << k);
        let hit = self.s.m.bin(c, Bin::And, mask, bit);
        let in_delta = self.s.m.cmp(c, pred::NE, hit, zero);
        // The entries before it that are in the delta table: where it lies in it.
        let below = self.s.m.i32(((1u64 << k) - 1) as u32);
        let lower = self.s.m.bin(c, Bin::And, mask, below);
        let rank = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[lower]);
        let at = self.s.m.bin(c, Bin::Add, delta, rank);
        Some(self.s.m.select(c, in_delta, at, plain))
    }
}

impl Lower<'_> {
    /// The root parameters (by their root slot) whose tables the program reads only at constant entries its
    /// resource list names: every `s_load` from the table's address is at a constant offset (no dynamic index, no
    /// scalar offset register, no waterfall loop) in a named entry, and every descriptor read from it is a scalar
    /// load (no per-lane fetch) of a named entry. The host then makes only the named entries of the table it makes
    /// afresh for a call (`VICTORY_SPARSE_TABLES`, `draw::sparse`): no other entry can be read. Metadata only, it
    /// does not change the code emitted. A program with a spilled user-data table has none.
    pub(super) fn sparse_find(&self) -> Vec<u8> {
        let native = self.x.native;
        let layout = &native.layout;
        if crate::spill::is_spilled(native) {
            return Vec::new();
        }
        let named = |p: usize, k: u32| {
            native
                .used
                .iter()
                .any(|u| u.root == RootType::Table && u.user_data == layout[p].user_data && u.table_offset_dwords / 8 == k)
        };
        let mut ok: Vec<bool> = layout
            .iter()
            .map(|rp| rp.root == RootType::Table && native.used.iter().any(|u| u.root == RootType::Table && u.user_data == rp.user_data))
            .collect();
        for (site, a) in &self.x.res.scalar {
            if !ok.get(a.param).copied().unwrap_or(false) {
                continue;
            }
            let inst: &Inst = &self.x.p.blocks[site.0].insts[site.1];
            let fine = a.dynamic.is_none()
                && !self.x.res.waterfall.loads.contains(site)
                && inst.name().starts_with("s_load_dword")
                && matches!(&inst.fields, Fields::Smem { soffset: Operand::Scalar { code: NULL, .. }, .. })
                && named(a.param, a.offset >> 5);
            if !fine {
                ok[a.param] = false;
            }
        }
        for d in &self.x.res.descriptors {
            for leaf in d.source.leaves() {
                match leaf {
                    Source::Loaded { load, first } => {
                        let Some(a) = self.scalar.get(load) else { continue };
                        let Some(good) = ok.get_mut(a.param) else { continue };
                        let k = a.offset.wrapping_add(4 * u32::from(*first)) >> 5;
                        if !named(a.param, k) {
                            *good = false;
                        }
                    }
                    Source::Fetched { load, .. } => {
                        if let Some(a) = self.scalar.get(load)
                            && let Some(good) = ok.get_mut(a.param)
                        {
                            *good = false;
                        }
                    }
                    _ => {}
                }
            }
        }
        // (A root slot two parameters share is sparse only if both are.)
        let mut slots: Vec<u8> = (0..layout.len())
            .filter(|&p| ok[p] && (0..layout.len()).all(|q| q == p || layout[q].slot != layout[p].slot || ok[q]))
            .map(|p| layout[p].slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        slots
    }
}

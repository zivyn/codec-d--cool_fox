//! Two switches for the accesses to title memory, both off by default and both part of the
//! translation (the shader cache keys on the text of the variables).
//!
//! `VICTORY_STORE_READS_UAV=1`: a `glc` access (a load or a store; an atomic's `glc` asks for the
//! old value, not for coherence) takes a globally coherent handle where it reaches title memory
//! (by address: [`Lower::memory`]) or a table's UAV ([`Lower::find_coherent`]). On the console a
//! `glc` load passes the compute unit's cache and sees what other groups of the dispatch have
//! just written (the structure builder's refit and treelet passes read the boxes their neighbours
//! stored); on the host a plain UAV read may be served from a cache that never sees it. Without
//! the switch only the builder's programs (a spilled user-data table) and the loads of loops that
//! wait are coherent. The other half of the idea (a program that stores reads title memory
//! through the UAV of the page it writes and not through a raw SRV, which on NVIDIA may not see
//! the dispatch's own writes) has nothing to do here: title memory by address is read through the
//! UAV view of the host copy always, the one that is written.
//!
//! `VICTORY_IDXEN_CHECK=1`: an indexed access (`idxen`) through a buffer descriptor built around a
//! root view, whose out-of-bounds select (dword 3, bits 28-29) is 0 or 1, checks the index against
//! the descriptor's record count (dword 2), as the console does: a lane whose index is not below
//! it (an index that wrapped to -1 is not) loads 0, stores nothing, and its atomic does nothing
//! and returns 0. Without the switch the access goes where the index says, which for a
//! root view of title memory may be a neighbour's bytes.
//!
//! Both are read once, when a program is translated.

use super::{Bin, Fields, Inst, Lower, Source, V, pred};

#[cfg(test)]
thread_local! {
    /// A test's choice of [`store_reads_uav`], for its thread only.
    pub(in crate::emit) static TEST_STORE_READS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// A test's choice of [`idxen_check`], for its thread only.
    pub(in crate::emit) static TEST_IDXEN: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_STORE_READS_UAV=1`: see the module.
pub(super) fn store_reads_uav() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STORE_READS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STORE_READS_UAV").is_some_and(|v| v == "1"))
}

/// `VICTORY_IDXEN_CHECK=1`: see the module.
pub(super) fn idxen_check() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_IDXEN.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IDXEN_CHECK").is_some_and(|v| v == "1"))
}

impl Lower<'_> {
    /// Notes whether the instruction about to be lowered is a `glc` load or store of memory
    /// ([`Lower::glc`]).
    pub(super) fn note_glc(&mut self, inst: &Inst) {
        self.glc = match &inst.fields {
            Fields::Smem { cache, .. }
            | Fields::Buffer { cache, .. }
            | Fields::Flat { cache, .. } => cache.glc && !inst.name().contains("atomic"),
            _ => false,
        };
    }

    /// Whether the access being lowered takes a globally coherent handle by its own `glc`
    /// (`VICTORY_STORE_READS_UAV`).
    pub(super) fn glc_coherent(&self) -> bool {
        self.glc && store_reads_uav()
    }

    /// For an indexed access through a root view, the lanes whose index is inside the
    /// descriptor's records (`VICTORY_IDXEN_CHECK`): `None` where no check is made (the switch is
    /// off, a descriptor that is no root view's, an out-of-bounds select that tests more than the
    /// index, an index that is a constant inside the records).
    /// shortcut: the console's other test of mode 0 (the offset against the stride) is left out.
    pub(super) fn idxen_inside(
        &mut self,
        src: &Source,
        index: Option<V>,
        typed: bool,
    ) -> Option<V> {
        if !idxen_check() || typed {
            return None;
        }
        let (Source::Built { address, words, .. }, Some(ix)) = (src, index) else {
            return None;
        };
        if address.param >= self.x.native.layout.len() || (words[1] >> 28 & 3) > 1 {
            return None;
        }
        if self
            .s
            .m
            .int_value(ix)
            .is_some_and(|x| (x as u32) < words[0])
        {
            return None;
        }
        let records = self.s.m.i32(words[0]);
        Some(self.s.m.cmp(self.cur, pred::IULT, ix, records))
    }

    /// The lanes that access memory: `guard`'s, less those `inside` the records ([`Lower::idxen_inside`])
    /// does not hold.
    pub(super) fn idxen_access(&mut self, guard: Option<V>, inside: Option<V>) -> Option<V> {
        match (guard, inside) {
            (Some(g), Some(k)) => Some(self.s.m.bin(self.cur, Bin::And, g, k)),
            (g, k) => g.or(k),
        }
    }

    /// A loaded dword, 0 in the lanes `inside` does not hold.
    pub(super) fn idxen_ranged(&mut self, inside: Option<V>, x: V) -> V {
        match inside {
            Some(k) => {
                let zero = self.s.m.i32(0);
                self.s.m.select(self.cur, k, x, zero)
            }
            None => x,
        }
    }
}

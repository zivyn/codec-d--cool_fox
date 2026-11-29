//! Sparse tables (`VICTORY_SPARSE_TABLES=1`): a table the host makes afresh for a call holds only the entries the
//! program reads.
//!
//! A table that holds a constant buffer (or reaches past the host's slots) is made afresh for each call in dynamic
//! heap slots, and `State::tables` made *every* slot of its span: from the table's first entry to the highest the
//! program's resource list names, a descriptor copy, a keep and a key record for each, the entries between the named
//! ones too ("a shader may index past the entries its list names"). The census of a world frame (ind5.md) says
//! what that costs: an indirect dispatch's fresh tables span 62.9 slots for 19.8 entries it names, a mesh dispatch's
//! 15.7 for 9.9, an indirect draw's 190.7 for 50.2, an indexed one's 111.8 for 23.5: 57 % of the slots made are
//! entries no shader of the call reads, and a dispatch has the most of them (3.2 times the slots of a mesh call), which
//! is the largest part of why its `bind` costs ~97 us against ~11 us.
//!
//! The translator says which tables a program reads only at the entries its list names (`HostShader::sparse`: every
//! scalar load from the table's address is at a constant offset in a named entry, none through a dynamic index, a
//! waterfall loop or a per-lane fetch; `lower/overlay.rs sparse_find`). For such a group, with the switch on, the host
//! makes only the named entries (a view or a constant-buffer copy each, and what `readable` asks of them), leaves the
//! others' slots as they were (nothing reads them) and knows the table by the records of the named entries alone, so
//! a change in an entry nobody reads does not make a table again. The table's span (`n`, the slots the call takes)
//! is the same: the shader reads entry `k` at the table's first slot plus `k`, as before.
//!
//! Left as they were: a group whose entries a call picks by an index from root state (`TableGroup::indexed`), a
//! program with a spilled user-data table, and every program without the translator's note (the switch off, or a
//! cache entry of the translation before it).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The bit a sparse table's key sets in its size, so that a table made sparse is not found by a program that reads
/// all of it, nor the other way (their hashes are other numbers anyway).
pub(super) const KEY: u32 = 1 << 31;

/// Whether the host makes sparse tables sparse (`VICTORY_SPARSE_TABLES=1`; the A/B flips it).
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_SPARSE_TABLES")
}

/// Since the last line: tables made sparse, the entries they made, the slots of their spans.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Tables made afresh, by kind of call (graphics 0, compute 1): how many, the slots of their spans, the entries their
/// programs name, how many of them the program reads only at those (`HostShader::sparse`): the census the switch is
/// judged by, whether or not it is on.
static FRESH: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

/// A table was made afresh for a call (`compute`: a dispatch's) of a group that names `named` entries in a span of
/// `span` slots; `sparse`: the program reads it only at those.
pub(super) fn fresh(compute: bool, span: u32, named: usize, sparse: bool) {
    let c = &FRESH[usize::from(compute)];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(u64::from(span), Relaxed);
    c[2].fetch_add(named as u64, Relaxed);
    c[3].fetch_add(u64::from(sparse), Relaxed);
}

/// Tables made afresh, by why they are (a constant buffer only 0, past the host's slots only 1, both 2): how many, the
/// slots of their spans, the entries their programs name, the constant buffers among those (the census that
/// scopes the bindless level 2: a table that needs no snapshot is read in place already).
static WHY: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];

/// A table was made afresh because of a constant buffer (`cbv`) and/or because it reaches past the host's slots
/// (`past`): the `span` slots, `named` entries of which `cbvs` are constant buffers.
#[cfg(feature = "diagnostics")]
pub(super) fn why(cbv: bool, past: bool, span: u32, named: usize, cbvs: usize) {
    let c = &WHY[match (cbv, past) {
        (_, false) => 0,
        (false, true) => 1,
        (true, true) => 2,
    }];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(u64::from(span), Relaxed);
    c[2].fetch_add(named as u64, Relaxed);
    c[3].fetch_add(cbvs as u64, Relaxed);
}

/// A table was made sparse: `made` entries of a span of `span` slots.
pub(super) fn made(made: u64, span: u64) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(made, Relaxed);
    COUNTS[2].fetch_add(span, Relaxed);
}

/// The line of what the sparse tables came to, per frame.
pub(crate) fn line(frames: f64) {
    let f: Vec<[u64; 4]> = FRESH
        .iter()
        .map(|k| std::array::from_fn(|i| k[i].swap(0, Relaxed)))
        .collect();
    if f[0][0] + f[1][0] > 0 && frames > 0.0 {
        let part = |k: &[u64; 4]| {
            let n = k[0].max(1) as f64;
            format!(
                "{:.0} made ({:.1} slots each, {:.1} entries named, {:.0} % of them read only at the named)",
                k[0] as f64 / frames,
                k[1] as f64 / n,
                k[2] as f64 / n,
                100.0 * k[3] as f64 / n
            )
        };
        tracing::info!(
            "fresh tables per frame by call: graphics {}; dispatches {}",
            part(&f[0]),
            part(&f[1])
        );
    }
    let w: Vec<[u64; 4]> = WHY.iter().map(|k| std::array::from_fn(|i| k[i].swap(0, Relaxed))).collect();
    if w.iter().any(|k| k[0] > 0) && frames > 0.0 {
        let part = |name: &str, k: &[u64; 4]| {
            let n = k[0].max(1) as f64;
            format!(
                "{name} {:.0} ({:.1} slots, {:.1} entries named, {:.1} of them constant buffers)",
                k[0] as f64 / frames,
                k[1] as f64 / n,
                k[2] as f64 / n,
                k[3] as f64 / n
            )
        };
        tracing::info!(
            "fresh tables per frame by why (the scope of bindless level 2): {}; {}; {}",
            part("a constant buffer only", &w[0]),
            part("past the host's slots only", &w[1]),
            part("both", &w[2])
        );
    }
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if c[0] == 0 || frames <= 0.0 {
        return;
    }
    tracing::info!(
        "sparse tables per frame (VICTORY_SPARSE_TABLES): {:.0} tables made with only the entries the program names ({:.1} entries made of a span of {:.1} slots each, {:.0} % of the slots left unmade)",
        c[0] as f64 / frames,
        c[1] as f64 / c[0] as f64,
        c[2] as f64 / c[0] as f64,
        100.0 * (1.0 - c[1] as f64 / c[2].max(1) as f64),
    );
}

//! Diagnostics: which indirect executions have arguments the CPU knows before the card runs them
//! (`VICTORY_ARGS_CENSUS=1`, the diagnostics exe). Nothing is changed: it counts, and says per frame what the
//! lever "an execution whose arguments are known is a plain draw or dispatch" could reach, and whether it would be
//! exact.
//!
//! The title makes ~3,700 `ExecuteIndirect` calls a frame, each 2.8 to 5 microseconds on the card and each behind a
//! pass of ours that clamps its record (`crate::indirect`). A call whose record is the same in every frame (a mesh
//! the title draws with a fixed count of groups, a table the CPU filled) could be `DispatchMesh(x, y, z)` with the
//! record's numbers, and its clamp pass could go. That is exact only if nothing writes the record between the
//! moment the host reads it (when the call is recorded) and the moment the card runs the call. What writes a
//! record: a shader (a culling pass that fills the counts: the usual source of indirect arguments), a copy the
//! title makes with the card (the host does these at submission, in title memory), the title's own CPU writes after the
//! call was recorded. Memory that the title's page protection forbids to the card ([`known`]'s `ReadOnly`, the
//! registry of `shadow::title_memory_gpu_readonly`) cannot be written by a shader or a card copy; a copy of title
//! memory no shader was ever declared to write (`Shadow::written`, outside place) is the same in practice, not by
//! contract: a first write may be declared by a list recorded after this one and run before it.
//!
//! So per execution of one record without a count buffer the census says how its arguments lie (read-only memory,
//! a copy never declared written, or written), reads the record where it is known, and says how much work it asks
//! for (none, one group or draw, two to eight, more), and at the end of the frame reads the record again: how many
//! are the same, how many changed. A lever built on this takes the first two columns, and the last must read
//! zero changed.

// (Without diagnostics nothing calls it; the pure parts have tests that run in every build.)
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::sync::Mutex;

/// Whether the census is on (`VICTORY_ARGS_CENSUS=1`, diagnostics exe).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(feature = "diagnostics")
        && *ON.get_or_init(|| std::env::var_os("VICTORY_ARGS_CENSUS").is_some_and(|v| v == "1"))
}

/// How the arguments of an execution lie, as far as writers go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Known {
    /// In title memory the page protection forbids the card to write.
    ReadOnly,
    /// In a copy no shader was declared to write, not in place.
    Never,
    /// In a copy shaders were declared to write (or in place, where a write is not declared).
    Written,
}

/// How the arguments lie: `read_only` (the whole record is in memory the card may not write), `written` (the copy has
/// shaders declared to write it), `in_place` (the copy is title memory itself: shader writes are not declared).
pub(crate) fn known(read_only: bool, written: bool, in_place: bool) -> Known {
    if read_only {
        Known::ReadOnly
    } else if written || in_place {
        Known::Written
    } else {
        Known::Never
    }
}

/// The place of an execution's kind in the counts: draw, indexed draw, dispatch, mesh dispatch (PC numbering 0, 1, 2, 10).
pub(crate) fn slot(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(0),
        1 => Some(1),
        2 => Some(2),
        10 => Some(3),
        _ => None,
    }
}

/// The names of the kinds, by [`slot`].
const NAMES: [&str; 4] = ["draw", "indexed draw", "dispatch", "mesh dispatch"];

/// How much work a record asks for: 0 none, 1 one group or one instance of one thing, 2 two to eight, 3 more. A draw's
/// record starts with the vertex or index count and the instance count, a dispatch's with the groups of its three
/// dimensions.
pub(crate) fn work(kind: u32, words: [u32; 3]) -> usize {
    let n = match kind {
        0 | 1 => u128::from(words[0]) * u128::from(words[1]),
        _ => u128::from(words[0]) * u128::from(words[1]) * u128::from(words[2]),
    };
    match n {
        0 => 0,
        1 => 1,
        2..=8 => 2,
        _ => 3,
    }
}

#[derive(Clone, Copy)]
struct Counts {
    total: u64,
    /// One record and no count buffer.
    single: u64,
    /// By [`Known`]: read-only, never written, written.
    lies: [u64; 3],
    /// Of the read-only and never-written ones, by [`work`].
    asks: [u64; 4],
    unreadable: u64,
    /// At the end of the frame the record was the same, or had changed.
    same: u64,
    changed: u64,
}

const NONE: Counts = Counts {
    total: 0,
    single: 0,
    lies: [0; 3],
    asks: [0; 4],
    unreadable: 0,
    same: 0,
    changed: 0,
};

struct Census {
    kinds: [Counts; 4],
    /// The records read this frame whose arguments are known: where, what they said, and the kind's place.
    seen: Vec<(usize, [u32; 3], usize)>,
}

static CENSUS: Mutex<Census> = Mutex::new(Census {
    kinds: [NONE; 4],
    seen: Vec::new(),
});

/// Reads the first three words of the record at `at`; `None` if title memory there is not readable.
fn words_at(at: usize) -> Option<[u32; 3]> {
    let mut bytes = [0u8; 12];
    if !crate::host::read_into(at as *const u8, &mut bytes) {
        return None;
    }
    Some(std::array::from_fn(|i| {
        u32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ])
    }))
}

/// An execution of `kind` with its record at `arguments` (`len` bytes of it), in `shadow`; `single`: one record and no
/// count buffer.
pub(crate) fn note(
    kind: u32,
    single: bool,
    arguments: u64,
    len: u64,
    shadow: &crate::shadow::Shadow,
) {
    let Some(slot) = slot(kind) else {
        return;
    };
    let how = known(
        crate::shadow::wholly_gpu_readonly(arguments, len),
        shadow.written(),
        shadow.in_place(),
    );
    // The record is read outside the lock: title memory.
    let read = (single && how != Known::Written).then(|| words_at(arguments as usize));
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = &mut census.kinds[slot];
    c.total += 1;
    if !single {
        return;
    }
    c.single += 1;
    c.lies[how as usize] += 1;
    match read {
        Some(Some(words)) => {
            c.asks[work(kind, words)] += 1;
            census.seen.push((arguments as usize, words, slot));
        }
        Some(None) => c.unreadable += 1,
        None => {}
    }
}

/// A frame ended: the records read in it are read again.
pub(crate) fn frame_end() {
    if !on() {
        return;
    }
    let seen = std::mem::take(&mut CENSUS.lock().unwrap_or_else(|e| e.into_inner()).seen);
    let mut tally = [(0u64, 0u64); 4];
    for (at, words, slot) in seen {
        match words_at(at) {
            Some(now) if now == words => tally[slot].0 += 1,
            _ => tally[slot].1 += 1,
        }
    }
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    for (c, (same, changed)) in census.kinds.iter_mut().zip(tally) {
        c.same += same;
        c.changed += changed;
    }
}

/// The line of what the executions' arguments are, per frame (the frame-rate line).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let kinds = std::mem::replace(
        &mut CENSUS.lock().unwrap_or_else(|e| e.into_inner()).kinds,
        [NONE; 4],
    );
    let per = |v: u64| v as f64 / frames;
    for (name, c) in NAMES.iter().zip(kinds) {
        if c.total == 0 {
            continue;
        }
        let sure = c.lies[0] + c.lies[1];
        tracing::info!(
            "indirect {name} executions per frame (VICTORY_ARGS_CENSUS): {:.0}, of them {:.0} one record without a count; the record lies in memory the card may not write {:.0}, in a copy no shader was declared to write {:.0}, in one that was {:.0}; of the {:.0} known ones {:.0} ask for no work, {:.0} for one, {:.0} for two to eight, {:.0} for more, {:.0} not readable; at the frame's end {:.0} read the same and {:.0} had changed",
            per(c.total),
            per(c.single),
            per(c.lies[0]),
            per(c.lies[1]),
            per(c.lies[2]),
            per(sure),
            per(c.asks[0]),
            per(c.asks[1]),
            per(c.asks[2]),
            per(c.asks[3]),
            per(c.unreadable),
            per(c.same),
            per(c.changed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_the_card_may_not_write_is_known_whatever_the_copy_says() {
        assert_eq!(known(true, true, true), Known::ReadOnly);
        assert_eq!(known(true, false, false), Known::ReadOnly);
    }

    #[test]
    fn a_copy_shaders_write_or_that_is_in_place_is_not_known() {
        assert_eq!(known(false, true, false), Known::Written);
        // In place the shaders' writes are not declared: the flag cannot say it was never written.
        assert_eq!(known(false, false, true), Known::Written);
        assert_eq!(known(false, false, false), Known::Never);
    }

    #[test]
    fn only_the_four_kinds_of_one_argument_signatures_are_counted() {
        assert_eq!(slot(0), Some(0));
        assert_eq!(slot(1), Some(1));
        assert_eq!(slot(2), Some(2));
        assert_eq!(slot(10), Some(3));
        assert_eq!(slot(3), None);
        assert_eq!(slot(u32::MAX), None);
    }

    #[test]
    fn the_work_a_record_asks_for_is_counted_by_kind() {
        // A dispatch's three dimensions multiply; an empty one in any of them is no work.
        assert_eq!(work(2, [8, 1, 1]), 2);
        assert_eq!(work(2, [9, 1, 1]), 3);
        assert_eq!(work(2, [1, 1, 1]), 1);
        assert_eq!(work(2, [0, 5, 5]), 0);
        assert_eq!(work(10, [2, 2, 2]), 2);
        assert_eq!(work(10, [3, 3, 1]), 3);
        // A draw's first two words: the count of vertices and of instances (the third word is not asked).
        assert_eq!(work(0, [3, 1, 0]), 2);
        assert_eq!(work(0, [3, 0, 7]), 0);
        assert_eq!(work(1, [1, 1, 99]), 1);
        // Large numbers do not wrap.
        assert_eq!(work(2, [u32::MAX, u32::MAX, u32::MAX]), 3);
    }
}

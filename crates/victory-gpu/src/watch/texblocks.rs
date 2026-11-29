//! TEXIDX2: the blocks of title memory under textures picked by index that `crate::texwatch` watches.
//!
//! Whatever could make what is known of a block wrong goes through two places of this file's parent: a block's bit is
//! cleared ([`super::unpublish`]: a write faulted into the handler and opened it, at any of the views of its page, the
//! runtime remapped it, our own write opened it) and an asking noted it written ([`super::Journal::note`]). Both
//! tell this module of the blocks it was asked to watch; the texture pass takes them once a frame
//! ([`take_touched`]) and asks about the textures that lie there. Nothing here locks: the title's threads call it from
//! the handler of their faults.

use super::Bits;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Blocks a texture of the pass lies in.
static WATCHED: Bits = Bits::new();
/// Watched blocks something touched since the pass last took them.
static TOUCHED: Bits = Bits::new();

/// Since the start: watched blocks a write opened (at the guarded view or at another one of the same pages), and watched
/// blocks an asking noted written.
static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A block was opened (`opened`) or noted written (not): remembered if it is watched.
#[inline]
pub(super) fn touched(block: usize, opened: bool) {
    if WATCHED.any(block, block + 1) {
        SEEN[usize::from(!opened)].fetch_add(1, Relaxed);
        TOUCHED.set(block);
    }
}

/// The blocks `[first, last)` are watched from now on.
pub(crate) fn watch(first: usize, last: usize) {
    for block in first..last {
        WATCHED.set(block);
    }
}

/// The block is not watched any more.
pub(crate) fn unwatch(block: usize) {
    WATCHED.clear(block);
    TOUCHED.clear(block);
}

/// How many times a watched block was opened by a write (or a remapping) and noted written, since the start.
pub(crate) fn seen() -> [u64; 2] {
    [SEEN[0].load(Relaxed), SEEN[1].load(Relaxed)]
}

/// The watched blocks something touched since the last call, which forgets them. (A touch that comes while this
/// runs is kept for the next call: the bit is taken before the block is listed.)
pub(crate) fn take_touched() -> Vec<usize> {
    let mut out = Vec::new();
    let pieces = TOUCHED.1.load(std::sync::atomic::Ordering::SeqCst);
    for piece in 0..pieces {
        let first = piece * Bits::WORDS;
        if TOUCHED.piece(first).is_none() {
            continue;
        }
        for word in first..first + Bits::WORDS {
            let mut bits = TOUCHED.word(word);
            while bits != 0 {
                let block = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if TOUCHED.take(block) {
                    out.push(block);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::PAGE as BLOCK;

    #[test]
    fn only_watched_blocks_are_remembered_and_taken_once() {
        // Blocks far from anything else a test uses.
        let base = 0x7e00_0000_0000usize / BLOCK + 0x100;
        touched(base, true);
        assert!(
            !take_touched().contains(&base),
            "not watched: not remembered"
        );
        watch(base, base + 3);
        touched(base + 1, true);
        touched(base + 2, false);
        touched(base + 1, true);
        let mut got: Vec<usize> = take_touched()
            .into_iter()
            .filter(|b| (base..base + 3).contains(b))
            .collect();
        got.sort_unstable();
        assert_eq!(got, [base + 1, base + 2]);
        assert!(
            take_touched().iter().all(|b| !(base..base + 3).contains(b)),
            "taken once"
        );
        let [opened, noted] = seen();
        assert!(opened >= 2 && noted >= 1);
        for block in base..base + 3 {
            unwatch(block);
        }
        touched(base + 1, true);
        assert!(
            take_touched().iter().all(|b| !(base..base + 3).contains(b)),
            "not watched any more"
        );
    }
}

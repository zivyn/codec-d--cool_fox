//! The shelf's book: which blocks stand, how much of each is cut, and the rules that need no card (SHELF1).
//!
//! A block is a heap of the card's memory made ahead; a piece is `len` bytes of it that a copy's buffer is placed at. Pieces
//! are cut from the front of a block and never cut again: the memory of a block that was made and never used is zero, as
//! a committed buffer's is, and a piece given back would hold what its buffer wrote. What is never cut is what the shelf
//! offers; a block is dropped from the book when it is released (the heap stays alive while a buffer is placed in it).
//!
//! The size class of a piece is its length rounded up to 64 KiB, which is how every copy's size reaches the card
//! (`shadow::make_copy` rounds the same way), so a request takes exactly what it needs and no more: there is no class wider
//! than the buffer, and so no buffer whose width differs from its copy's. What fits is decided by the room a block has left,
//! best fit first (the block with the least room that still holds the piece), so that the tails of blocks serve the small
//! requests, the big ones find whole blocks and the blocks never touched are the ones that can be released.
//!
//! Nothing here asks the system for anything: the tests run without a card.

/// Buffers lie at multiples of 64 KiB in a heap, and a copy's size is rounded to that.
pub(super) const GRAIN: u64 = 64 << 10;

/// The bytes of a block when nothing says otherwise.
pub(super) const BLOCK: u64 = 64 << 20;

/// The bytes a copy of `size` takes of a block: its size rounded up to a whole 64 KiB.
pub(super) fn piece_len(size: u64) -> u64 {
    size.max(1).next_multiple_of(GRAIN)
}

/// The bucket of the histogram for a piece of `len` bytes: 0 is 64 KiB, 1 is 128 KiB, and so on by powers of two, the last
/// is 128 MiB and more.
pub(super) fn class_of(len: u64) -> usize {
    let steps = (len.max(GRAIN).next_power_of_two() / GRAIN).trailing_zeros() as usize;
    steps.min(CLASSES - 1)
}

/// The buckets of [`class_of`].
pub(super) const CLASSES: usize = 12;

/// The lengths of the blocks that make `target` bytes: whole blocks of `block` bytes and a last block of what is left if that
/// is at least a quarter of one (the rest is not made: a heap of a few MiB is a call to the system for little).
pub(super) fn blocks_for(target: u64, block: u64) -> Vec<u64> {
    let block = piece_len(block);
    let mut out = vec![block; (target / block) as usize];
    let rest = (target % block) / GRAIN * GRAIN;
    if rest >= block / 4 {
        out.push(rest);
    }
    out
}

/// The bytes the shelf is to make: a number of MB from the switch, else what the card's cap allows for copies (big copies
/// go up to half as much again as `most`) less what copies made before the shelf hold (`held`) and a margin.
pub(super) fn target_for(most: u64, held: u64, margin: u64, set: Option<u64>) -> u64 {
    match set {
        Some(bytes) => bytes,
        None => (most + most / 2).saturating_sub(held.saturating_add(margin)),
    }
}

/// Whether making a block of `len` bytes would take the card's use past `pct` hundredths of its budget.
pub(super) fn over_line(budget: u64, used: u64, len: u64, pct: u64) -> bool {
    budget > 0 && used.saturating_add(len).saturating_mul(100) > budget.saturating_mul(pct)
}

/// The moment the standing blocks are given back (milliseconds since the shelf began): `hold` ms after the last take once
/// something was taken, `idle` ms after the start if nothing ever was.
pub(super) fn release_at(began: u64, last_take: Option<u64>, hold: u64, idle: u64) -> u64 {
    match last_take {
        Some(at) => at.saturating_add(hold),
        None => began.saturating_add(idle),
    }
}

/// One block of the book.
struct Slot<B> {
    handle: B,
    len: u64,
    /// The front of what was never cut.
    next: u64,
}

impl<B> Slot<B> {
    fn left(&self) -> u64 {
        self.len - self.next
    }
}

/// The blocks the shelf offers.
pub(super) struct Book<B> {
    blocks: Vec<Slot<B>>,
}

/// What a release gave up: the bytes of the blocks that were never cut again, and the handles of the blocks dropped from the
/// book (the caller lets them go; a block with a buffer placed in it lives on through that buffer).
pub(super) struct Released<B> {
    pub(super) bytes: u64,
    pub(super) blocks: Vec<B>,
}

impl<B: Clone> Book<B> {
    pub(super) const fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    /// A block of `len` bytes (a multiple of 64 KiB) joins the book.
    pub(super) fn add(&mut self, handle: B, len: u64) {
        let len = len / GRAIN * GRAIN;
        if len > 0 {
            self.blocks.push(Slot {
                handle,
                len,
                next: 0,
            });
        }
    }

    /// The bytes never cut, of every block the book offers.
    pub(super) fn free(&self) -> u64 {
        self.blocks.iter().map(Slot::left).sum()
    }

    /// The bytes of the blocks the book offers.
    #[cfg(test)]
    pub(super) fn total(&self) -> u64 {
        self.blocks.iter().map(|b| b.len).sum()
    }

    #[cfg(test)]
    pub(super) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// A piece for a buffer of `size` bytes: the block it is cut from and where. The block with the least room that holds
    /// it; the first of them on a tie. `None`: none holds it (the buffer is made as it was before the shelf).
    pub(super) fn cut(&mut self, size: u64) -> Option<(B, u64)> {
        let len = piece_len(size);
        let at = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.left() >= len)
            .min_by_key(|(i, b)| (b.left(), *i))
            .map(|(i, _)| i)?;
        let block = &mut self.blocks[at];
        let start = block.next;
        block.next += len;
        Some((block.handle.clone(), start))
    }

    /// Gives back what is not wanted: with `keep` bytes of room left for later passes, kept in the blocks with the most room
    /// (blocks never touched first), the rest dropped from the book. `keep` 0 drops every block.
    pub(super) fn release(&mut self, keep: u64) -> Released<B> {
        let mut order: Vec<usize> = (0..self.blocks.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(self.blocks[i].left()), i));
        let mut kept = 0u64;
        let mut stay = vec![false; self.blocks.len()];
        for i in order {
            if kept >= keep {
                break;
            }
            kept += self.blocks[i].left();
            stay[i] = true;
        }
        let mut out = Released {
            bytes: 0,
            blocks: Vec::new(),
        };
        let mut index = 0;
        self.blocks.retain(|b| {
            let keeps = stay[index];
            index += 1;
            if !keeps {
                out.bytes += b.left();
                out.blocks.push(b.handle.clone());
            }
            keeps
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;

    fn book(blocks: &[u64]) -> Book<usize> {
        let mut book = Book::new();
        for (i, len) in blocks.iter().enumerate() {
            book.add(i, *len);
        }
        book
    }

    #[test]
    fn a_piece_is_the_size_rounded_to_64_kib() {
        assert_eq!(piece_len(1), 64 * KIB);
        assert_eq!(piece_len(64 * KIB), 64 * KIB);
        assert_eq!(piece_len(64 * KIB + 1), 128 * KIB);
        assert_eq!(piece_len(0), 64 * KIB);
        assert_eq!(piece_len(25 * MIB), 25 * MIB);
    }

    #[test]
    fn classes_are_by_powers_of_two_and_end_open() {
        assert_eq!(class_of(64 * KIB), 0);
        assert_eq!(class_of(65 * KIB), 1);
        assert_eq!(class_of(128 * KIB), 1);
        assert_eq!(class_of(MIB), 4);
        assert_eq!(class_of(4 * MIB), 6);
        assert_eq!(class_of(64 * MIB), 10);
        assert_eq!(class_of(128 * MIB), 11);
        assert_eq!(class_of(10_000 * MIB), CLASSES - 1);
    }

    #[test]
    fn a_request_takes_exactly_its_piece_and_the_next_one_follows() {
        let mut book = book(&[64 * MIB]);
        assert_eq!(book.cut(100 * KIB), Some((0, 0)));
        assert_eq!(book.cut(64 * KIB), Some((0, 128 * KIB)));
        assert_eq!(book.free(), 64 * MIB - 192 * KIB);
        assert_eq!(book.total(), 64 * MIB);
    }

    #[test]
    fn a_request_goes_to_the_block_with_the_least_room_that_holds_it() {
        let mut book = book(&[64 * MIB, 64 * MIB, 64 * MIB]);
        // Block 0 is cut to 10 MiB left, block 1 to 30 MiB left, block 2 untouched.
        assert_eq!(book.cut(54 * MIB), Some((0, 0)));
        assert_eq!(book.cut(34 * MIB), Some((1, 0)));
        // 8 MiB: the tail of block 0 (10 MiB) fits and is the tightest.
        assert_eq!(book.cut(8 * MIB), Some((0, 54 * MIB)));
        // 20 MiB: block 0 has 2 MiB, block 1 has 30: block 1.
        assert_eq!(book.cut(20 * MIB), Some((1, 34 * MIB)));
        // 60 MiB: only the untouched block holds it.
        assert_eq!(book.cut(60 * MIB), Some((2, 0)));
    }

    #[test]
    fn a_request_no_block_holds_misses_and_leaves_the_book_as_it_was() {
        let mut book = book(&[64 * MIB, 32 * MIB]);
        let free = book.free();
        assert_eq!(book.cut(65 * MIB), None);
        assert_eq!(book.cut(10_000 * MIB), None);
        assert_eq!(book.free(), free);
        // A tie goes to the first block.
        let mut tie = self::book(&[8 * MIB, 8 * MIB]);
        assert_eq!(tie.cut(MIB), Some((0, 0)));
        assert_eq!(tie.cut(MIB), Some((0, MIB)));
    }

    #[test]
    fn the_whole_of_a_block_can_be_cut_and_then_it_holds_nothing() {
        let mut book = book(&[MIB]);
        assert!(book.cut(512 * KIB).is_some());
        assert!(book.cut(512 * KIB).is_some());
        assert_eq!(book.free(), 0);
        assert_eq!(book.cut(64 * KIB), None);
    }

    #[test]
    fn blocks_for_makes_whole_blocks_and_a_last_one_of_a_quarter_or_more() {
        assert_eq!(blocks_for(256 * MIB, 64 * MIB), vec![64 * MIB; 4]);
        assert_eq!(
            blocks_for(300 * MIB, 64 * MIB),
            vec![64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB, 44 * MIB]
        );
        // 10 MiB over is under a quarter of a block: not made.
        assert_eq!(blocks_for(266 * MIB, 64 * MIB).len(), 4);
        assert_eq!(blocks_for(10 * MIB, 64 * MIB), Vec::<u64>::new());
        assert_eq!(blocks_for(0, 64 * MIB), Vec::<u64>::new());
        // A rest that is not a whole 64 KiB loses the part piece.
        assert_eq!(
            blocks_for(64 * MIB + 20 * MIB + 5, 64 * MIB),
            vec![64 * MIB, 20 * MIB]
        );
    }

    #[test]
    fn the_target_is_the_caps_ceiling_less_what_is_held_and_a_margin() {
        // 512 MB cap: big copies reach 768 MB; 182 MB were made before the shelf; a margin of 32.
        assert_eq!(target_for(512 * MIB, 182 * MIB, 32 * MIB, None), 554 * MIB);
        assert_eq!(target_for(512 * MIB, 0, 64 * MIB, None), 704 * MIB);
        // Held beyond the ceiling: nothing, not an underflow.
        assert_eq!(target_for(512 * MIB, 900 * MIB, 32 * MIB, None), 0);
        // The switch's number is the target, whatever the cap says.
        assert_eq!(
            target_for(512 * MIB, 182 * MIB, 32 * MIB, Some(100 * MIB)),
            100 * MIB
        );
    }

    #[test]
    fn the_budget_stop_is_a_line_on_the_cards_use_with_the_block_counted() {
        let budget = 7000 * MIB;
        // 60 % of 7000 is 4200: under it a block of 64 is made, over it not.
        assert!(!over_line(budget, 4000 * MIB, 64 * MIB, 60));
        assert!(!over_line(budget, 4136 * MIB, 64 * MIB, 60));
        assert!(over_line(budget, 4137 * MIB, 64 * MIB, 60));
        assert!(over_line(budget, 6000 * MIB, 64 * MIB, 60));
        // No budget known: no stop on it.
        assert!(!over_line(0, 6000 * MIB, 64 * MIB, 60));
        // No overflow.
        assert!(over_line(budget, u64::MAX, 64 * MIB, 60));
    }

    #[test]
    fn the_release_comes_after_the_last_take_or_the_idle_time() {
        assert_eq!(release_at(1_000, Some(70_000), 60_000, 300_000), 130_000);
        assert_eq!(release_at(1_000, None, 60_000, 300_000), 301_000);
        assert_eq!(release_at(u64::MAX, None, 60_000, 300_000), u64::MAX);
    }

    #[test]
    fn a_release_keeps_the_room_asked_for_in_the_roomiest_blocks_and_drops_the_rest() {
        let mut book = book(&[64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB]);
        // Block 0 is nearly used, block 1 half, blocks 2 and 3 untouched.
        assert!(book.cut(60 * MIB).is_some());
        assert!(book.cut(32 * MIB).is_some());
        // (The 32 went to block 1: the tightest of the untouched ones is a tie, the first, but block 0 has only 4 left.)
        let out = book.release(64 * MIB);
        // 64 MiB of room is kept in one untouched block (the first of the roomiest); the rest is dropped.
        assert_eq!(book.blocks(), 1);
        assert_eq!(book.free(), 64 * MIB);
        assert_eq!(out.blocks.len(), 3);
        assert_eq!(out.bytes, 4 * MIB + 32 * MIB + 64 * MIB);
    }

    #[test]
    fn a_release_of_nothing_kept_empties_the_book_and_one_of_more_than_it_has_keeps_all() {
        let mut book = book(&[64 * MIB, 64 * MIB]);
        assert!(book.cut(MIB).is_some());
        let all = book.release(10_000 * MIB);
        assert_eq!(all.blocks.len(), 0);
        assert_eq!(all.bytes, 0);
        assert_eq!(book.blocks(), 2);
        let none = book.release(0);
        assert_eq!(none.blocks.len(), 2);
        assert_eq!(none.bytes, 128 * MIB - MIB);
        assert_eq!(book.blocks(), 0);
        assert_eq!(book.free(), 0);
        assert_eq!(book.cut(64 * KIB), None);
    }

    #[test]
    fn what_was_cut_is_never_cut_again_after_a_release() {
        let mut book = book(&[64 * MIB]);
        assert_eq!(book.cut(10 * MIB), Some((0, 0)));
        let kept = book.release(64 * MIB);
        assert!(kept.blocks.is_empty());
        // The next piece begins where the last ended, not at 0.
        assert_eq!(book.cut(MIB), Some((0, 10 * MIB)));
    }
}

//! The shapes of the views of placed memory, each kept once.
//!
//! A view of placed memory is named in its record by its address and the number of its shape (its description without the
//! address): the table of shapes only grows, because the title copies descriptors as bytes and nothing says when the
//! last one naming a shape is gone. It was a `Vec` of shapes and a `BTreeMap` from shape to number: each shape (116
//! bytes) lived twice, the map's copy in nodes of eleven keys that are on the average two thirds full, ~290 bytes a
//! shape. The title does not stay at the kinds it has when the first minute is over: in CRIT-D1 the table passed
//! 964,856 shapes after 20 minutes of a run and grew by ~750 a second at the end (the view table's estimate
//! went from 63 to 279 MB, and the process's small allocations by 330 MB), so a long session leaks ~0.6 GB an hour.
//!
//! Now the shapes lie in chunks of [`CHUNK`] (no copy when the table grows, no slack of a doubled `Vec`), and the
//! number is found through a table of 64-bit slots, half full at most: the top half is the shape's hash, the low half
//! its number plus one (0: empty). The hash is kept so that the table grows without reading a shape. ~124 bytes a
//! shape, less than half; a lookup is a probe or two where the map's was twenty compares of 116 bytes.

use super::Shape;

/// Shapes in a chunk.
const CHUNK: usize = 4096;

/// The hash of a shape, as the half that sits in a slot: also where the shape starts in the table.
fn tag(shape: &Shape) -> u32 {
    let mut h = u64::from(shape.0) ^ 0xcbf2_9ce4_8422_2325;
    for &word in shape.1.iter().chain(shape.2.iter()) {
        h = (h.rotate_left(5) ^ u64::from(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    (h >> 32) as u32
}

pub(crate) struct Shapes {
    chunks: Vec<Vec<Shape>>,
    len: usize,
    /// A power of two of slots (or none yet), at most half of them used.
    slots: Vec<u64>,
}

impl Shapes {
    pub(crate) const fn new() -> Shapes {
        Shapes {
            chunks: Vec::new(),
            len: 0,
            slots: Vec::new(),
        }
    }

    #[cfg(any(test, all(windows, feature = "diagnostics")))]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The shape with number `number`.
    pub(crate) fn at(&self, number: usize) -> Option<&Shape> {
        self.chunks.get(number / CHUNK)?.get(number % CHUNK)
    }

    /// Every shape, in the order of their numbers.
    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Shape> {
        self.chunks.iter().flatten()
    }

    /// The number of `shape`, if it has one.
    pub(crate) fn get(&self, shape: &Shape) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let tag = tag(shape);
        let mask = self.slots.len() - 1;
        let mut at = tag as usize & mask;
        loop {
            let slot = self.slots[at];
            if slot == 0 {
                return None;
            }
            if (slot >> 32) as u32 == tag {
                let number = slot as u32 - 1;
                if self.at(number as usize) == Some(shape) {
                    return Some(number);
                }
            }
            at = (at + 1) & mask;
        }
    }

    /// The number of `shape`, a new one if it has none; `None` when it has none and `limit` shapes are kept.
    pub(crate) fn number(&mut self, shape: Shape, limit: usize) -> Option<u32> {
        if let Some(number) = self.get(&shape) {
            return Some(number);
        }
        if self.len >= limit {
            return None;
        }
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        if self.chunks.last().is_none_or(|last| last.len() == CHUNK) {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        let number = self.len as u32;
        let tag = tag(&shape);
        self.chunks.last_mut()?.push(shape);
        self.len += 1;
        Self::place(&mut self.slots, tag, number);
        Some(number)
    }

    fn place(slots: &mut [u64], tag: u32, number: u32) {
        let mask = slots.len() - 1;
        let mut at = tag as usize & mask;
        while slots[at] != 0 {
            at = (at + 1) & mask;
        }
        slots[at] = u64::from(tag) << 32 | u64::from(number + 1);
    }

    /// Twice the slots (1,024 to begin with), the old ones carried over by their hashes.
    fn grow(&mut self) {
        let mut slots = vec![0u64; (self.slots.len() * 2).max(1024)];
        for &slot in self.slots.iter().filter(|&&s| s != 0) {
            Self::place(&mut slots, (slot >> 32) as u32, slot as u32 - 1);
        }
        self.slots = slots;
    }

    /// The bytes the table holds, for the memory line.
    #[cfg(all(windows, feature = "diagnostics"))]
    pub(crate) fn bytes(&self) -> u64 {
        (self.chunks.len() * CHUNK * size_of::<Shape>() + self.slots.len() * size_of::<u64>())
            as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn shape(seed: u64) -> Shape {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        };
        (
            seed.is_multiple_of(3),
            std::array::from_fn(|_| next()),
            std::array::from_fn(|_| next()),
        )
    }

    /// The table answers as the map it replaces did, across chunk and growth boundaries.
    #[test]
    fn shapes_are_numbered_as_a_map_numbers_them() {
        let mut shapes = Shapes::new();
        let mut model: BTreeMap<Shape, u32> = BTreeMap::new();
        for n in 0..60_000u64 {
            // Every third ask is for a shape seen before.
            let s = shape(if n % 3 == 2 { n / 2 } else { n });
            let expected = match model.get(&s) {
                Some(&number) => number,
                None => {
                    let number = model.len() as u32;
                    model.insert(s, number);
                    number
                }
            };
            assert_eq!(shapes.number(s, usize::MAX), Some(expected), "ask {n}");
        }
        assert_eq!(shapes.len(), model.len());
        for (s, &number) in &model {
            assert_eq!(shapes.get(s), Some(number));
            assert_eq!(shapes.at(number as usize), Some(s));
        }
        // A shape never given is not found, and the numbers run in order.
        assert_eq!(shapes.get(&shape(1 << 40)), None);
        assert_eq!(shapes.at(model.len()), None);
        assert!(
            shapes
                .iter()
                .eq((0..model.len()).map(|n| shapes.at(n).unwrap()))
        );
    }

    #[test]
    fn a_shape_is_told_from_one_that_differs_in_one_word_or_in_ordered_access() {
        let mut shapes = Shapes::new();
        let a = shape(7);
        let mut b = a;
        b.2[13] ^= 1;
        let mut c = a;
        c.0 = !c.0;
        let mut d = a;
        d.1[0] ^= 0x8000_0000;
        let numbers: Vec<_> = [a, b, c, d]
            .iter()
            .map(|s| shapes.number(*s, 10).unwrap())
            .collect();
        assert_eq!(numbers, [0, 1, 2, 3]);
        for (n, s) in [a, b, c, d].iter().enumerate() {
            assert_eq!(shapes.get(s), Some(n as u32));
        }
    }

    #[test]
    fn the_table_is_full_at_its_limit_and_a_known_shape_is_still_found() {
        let mut shapes = Shapes::new();
        for n in 0..100 {
            assert_eq!(shapes.number(shape(n), 100), Some(n as u32));
        }
        assert_eq!(shapes.number(shape(100), 100), None);
        assert_eq!(shapes.len(), 100);
        assert_eq!(shapes.number(shape(37), 100), Some(37));
    }

    /// Shapes whose words differ in a few bits only: the probing finds every one, and at most half the slots are used.
    #[test]
    fn near_shapes_do_not_lose_each_other() {
        let mut shapes = Shapes::new();
        let near =
            |n: u32| -> Shape { (false, [n; 14], std::array::from_fn(|k| k as u32 + (n >> 3))) };
        for n in 0..5000 {
            assert_eq!(shapes.number(near(n), usize::MAX), Some(n));
        }
        for n in 0..5000 {
            assert_eq!(shapes.get(&near(n)), Some(n));
        }
        assert!(shapes.slots.len() >= 2 * shapes.len());
    }
}

//! The queue between the title's thread and the thread that decodes (`VICTORY_APU_FAST`): a fixed ring of
//! plain values, one producer and one consumer at a time, no lock, no allocation after it is made.
//!
//! "One at a time" is the caller's: the producer side is always called under the connection's state lock and
//! the consumer side under its execution lock, so each side has one thread at any instant (not always the same
//! one: the title's thread may take the consumer's turn while the decoding thread is asleep).

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

/// A counter on a cache line of its own: the producer's writes do not bounce the consumer's line.
#[repr(align(64))]
struct Line(AtomicUsize);

pub(super) struct Ring<T: Copy> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    /// Next to take (written by the consumer).
    head: Line,
    /// Next to fill (written by the producer).
    tail: Line,
}

// SAFETY: a slot is written by the producer before `tail` passes it (Release) and read by the consumer after it
// has seen `tail` (Acquire); the producer writes it again only after `head` has passed it. Values are `Copy`.
unsafe impl<T: Copy + Send> Sync for Ring<T> {}
unsafe impl<T: Copy + Send> Send for Ring<T> {}

impl<T: Copy> Ring<T> {
    /// A ring of at least `wanted` places (a power of two).
    pub(super) fn new(wanted: usize) -> Self {
        let size = wanted.max(2).next_power_of_two();
        Ring {
            slots: (0..size)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
            mask: size - 1,
            head: Line(AtomicUsize::new(0)),
            tail: Line(AtomicUsize::new(0)),
        }
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// What is in it now (a count the other side may already have changed).
    pub(super) fn len(&self) -> usize {
        self.tail
            .0
            .load(Acquire)
            .wrapping_sub(self.head.0.load(Acquire))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Puts `value` at the end; gives it back if the ring is full.
    ///
    /// # Safety
    /// One thread at a time calls this.
    pub(super) unsafe fn push(&self, value: T) -> Result<(), T> {
        let tail = self.tail.0.load(Relaxed);
        if tail.wrapping_sub(self.head.0.load(Acquire)) > self.mask {
            return Err(value);
        }
        // SAFETY: the consumer is not past this place (the ring is not full), and no other producer.
        unsafe { (*self.slots[tail & self.mask].get()).write(value) };
        self.tail.0.store(tail.wrapping_add(1), Release);
        Ok(())
    }

    /// Takes the first, if there is one.
    ///
    /// # Safety
    /// One thread at a time calls this.
    pub(super) unsafe fn pop(&self) -> Option<T> {
        let head = self.head.0.load(Relaxed);
        if head == self.tail.0.load(Acquire) {
            return None;
        }
        // SAFETY: the producer wrote this place before it moved `tail` past it, and does not write it again until
        // `head` has passed it.
        let value = unsafe { (*self.slots[head & self.mask].get()).assume_init_read() };
        self.head.0.store(head.wrapping_add(1), Release);
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_full_ring_refuses_and_gives_the_value_back() {
        let ring = Ring::<u64>::new(3);
        assert_eq!(ring.capacity(), 4);
        for i in 0..4 {
            // SAFETY: one thread.
            assert!(unsafe { ring.push(i) }.is_ok());
        }
        // SAFETY: one thread.
        assert_eq!(unsafe { ring.push(9) }, Err(9));
        assert_eq!(ring.len(), 4);
        // SAFETY: one thread.
        assert_eq!(unsafe { ring.pop() }, Some(0));
        // SAFETY: one thread.
        assert!(unsafe { ring.push(9) }.is_ok());
        let rest: Vec<u64> = std::iter::from_fn(|| {
            // SAFETY: one thread.
            unsafe { ring.pop() }
        })
        .collect();
        assert_eq!(rest, [1, 2, 3, 9]);
        assert!(ring.is_empty());
    }

    #[test]
    fn two_threads_see_every_value_once_in_order() {
        const N: u64 = 400_000;
        let ring = Arc::new(Ring::<(u64, u64)>::new(64));
        let producer = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || {
                for i in 0..N {
                    let mut value = (i, !i);
                    // SAFETY: this is the only producer.
                    while let Err(back) = unsafe { ring.push(value) } {
                        value = back;
                        std::hint::spin_loop();
                    }
                }
            })
        };
        let mut next = 0;
        while next < N {
            // SAFETY: this is the only consumer.
            match unsafe { ring.pop() } {
                Some((i, inverse)) => {
                    assert_eq!((i, inverse), (next, !next), "in order and whole");
                    next += 1;
                }
                None => std::hint::spin_loop(),
            }
        }
        producer.join().unwrap();
        assert!(ring.is_empty());
    }
}

//! What the lists' commands bind of title memory that the card reads over the bus (`VICTORY_BUS_USE=1`).
//!
//! A copy of title memory has no side in the card's memory when the cap of copies is full, when the card's use is past its
//! line, or when it is a window (`VICTORY_CARD_WINDOWS_MB=0`, the default): shaders then read it, and write what they
//! store, across a PCIe 3.0 x8 link at ~6 GB/s, with a latency per dependent load. The code's own comments price it at 60
//! to 120 times a pass in the card's memory (a 21 MB working buffer), and the one move of 1-16 MiB buffers on the card
//! (V8) took the card's working time from 95 to 65 ms. Which copies are left out is first come, first served at the
//! world's load, so it is a state of the process; the stamps cannot say how much of the card's working time it is.
//!
//! This counts, for every range a list binds (`Shadow::refresh`, once as distinct in its list and once per bind) and
//! every range declared written (`Shadow::gpu_writes`, `shader_writes`), where the copy lies and whether it is a title
//! buffer or a window. A bound range is an upper bound of what the shaders read (the footprint of a shader narrows it
//! only where the code was analysed), so the line says "bound", and gives the milliseconds those bytes would take at the
//! bus's rate as a scale, not as a measure: compare it between a fast and a slow process and with the card's working time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Where the card finds a copy of title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// A buffer in the card's own memory (or mapped there): read at the card's speed.
    Card,
    /// A copy in the PC's memory, kept by us: read over the bus.
    Pc,
    /// Title memory itself under a buffer placed over it: read over the bus.
    InPlace,
}

/// What a copy of title memory is, for the count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Class {
    pub(crate) window: bool,
    pub(crate) place: Place,
}

impl Class {
    fn index(self) -> usize {
        usize::from(self.window) * 3
            + match self.place {
                Place::Card => 0,
                Place::Pc => 1,
                Place::InPlace => 2,
            }
    }
}

/// The classes, in the order of [`Class::index`].
const NAMES: [&str; 6] = [
    "buffers on the card",
    "buffers in the PC's memory",
    "buffers in place",
    "windows on the card",
    "windows in the PC's memory",
    "windows in place",
];

/// The fields counted for each class.
const BIND: usize = 0;
const BIND_BYTES: usize = 1;
const FRESH: usize = 2;
const FRESH_BYTES: usize = 3;
const WRITE: usize = 4;
const WRITE_BYTES: usize = 5;
const FIELDS: usize = 6;

static COUNTS: [AtomicU64; 6 * FIELDS] = [const { AtomicU64::new(0) }; 6 * FIELDS];

/// Whether the commands' bindings are counted (`VICTORY_BUS_USE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUS_USE").is_some_and(|v| v == "1"))
}

/// A list binds `bytes` of a copy of class `class`; `fresh` when it is the first time in the list.
pub(crate) fn bind(class: Class, bytes: u64, fresh: bool) {
    if !on() {
        return;
    }
    let at = class.index() * FIELDS;
    COUNTS[at + BIND].fetch_add(1, Ordering::Relaxed);
    COUNTS[at + BIND_BYTES].fetch_add(bytes, Ordering::Relaxed);
    if fresh {
        COUNTS[at + FRESH].fetch_add(1, Ordering::Relaxed);
        COUNTS[at + FRESH_BYTES].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Shaders of a list are declared to write `bytes` of a copy of class `class`.
pub(crate) fn write(class: Class, bytes: u64) {
    if !on() {
        return;
    }
    let at = class.index() * FIELDS;
    COUNTS[at + WRITE].fetch_add(1, Ordering::Relaxed);
    COUNTS[at + WRITE_BYTES].fetch_add(bytes, Ordering::Relaxed);
}

/// What the counts were since the last call, by class.
pub(crate) fn take() -> [[u64; FIELDS]; 6] {
    std::array::from_fn(|c| {
        std::array::from_fn(|f| COUNTS[c * FIELDS + f].swap(0, Ordering::Relaxed))
    })
}

/// The bus's rate the scale uses, bytes a second: PCIe 3.0 x8 as the 4060 sits on it.
const BUS_BYTES_PER_SECOND: f64 = 6.0e9;

/// The text of the line for `counts` over `frames` frames.
pub(crate) fn describe(counts: &[[u64; FIELDS]; 6], frames: f64) -> String {
    let mb = |b: u64| b as f64 / 1e6 / frames;
    let n = |c: u64| c as f64 / frames;
    let part = |i: usize| {
        let c = &counts[i];
        format!(
            "{} {:.1} MB in {:.0} ranges ({:.1} MB in {:.0} binds), declared written {:.1} MB in {:.0}",
            NAMES[i],
            mb(c[FRESH_BYTES]),
            n(c[FRESH]),
            mb(c[BIND_BYTES]),
            n(c[BIND]),
            mb(c[WRITE_BYTES]),
            n(c[WRITE])
        )
    };
    let off_card = [1usize, 2, 4, 5];
    let (distinct, binds, written) = off_card.iter().fold((0u64, 0u64, 0u64), |(a, b, w), &i| {
        (
            a + counts[i][FRESH_BYTES],
            b + counts[i][BIND_BYTES],
            w + counts[i][WRITE_BYTES],
        )
    });
    let ms = |bytes: u64| bytes as f64 / frames / BUS_BYTES_PER_SECOND * 1e3;
    format!(
        "title memory the lists bind, per frame, by where it lies (VICTORY_BUS_USE=1; distinct ranges in a list, then every bind): {}; {}; {}; {}; {}; {}. Off the card: {:.1} MB distinct = {:.1} ms of bus at 6 GB/s if every bound byte were read once, {:.1} MB in all binds = {:.1} ms; shader writes declared there {:.1} MB = {:.1} ms (a bound range is the most the shaders read, not a measure)",
        part(0),
        part(1),
        part(2),
        part(3),
        part(4),
        part(5),
        mb(distinct),
        ms(distinct),
        mb(binds),
        ms(binds),
        mb(written),
        ms(written)
    )
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let counts = take();
    if counts.iter().all(|c| c.iter().all(|&v| v == 0)) {
        return;
    }
    tracing::info!("{}", describe(&counts, frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classes() -> [Class; 6] {
        [
            Class {
                window: false,
                place: Place::Card,
            },
            Class {
                window: false,
                place: Place::Pc,
            },
            Class {
                window: false,
                place: Place::InPlace,
            },
            Class {
                window: true,
                place: Place::Card,
            },
            Class {
                window: true,
                place: Place::Pc,
            },
            Class {
                window: true,
                place: Place::InPlace,
            },
        ]
    }

    #[test]
    fn each_class_has_a_place_of_its_own_and_a_name() {
        let mut seen = [false; 6];
        for class in classes() {
            let i = class.index();
            assert!(!seen[i], "two classes share {i}");
            seen[i] = true;
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(NAMES.len(), 6);
        assert_eq!(classes()[4].index(), 4);
        assert!(NAMES[4].starts_with("windows") && NAMES[4].contains("PC"));
    }

    #[test]
    fn the_line_adds_up_what_is_off_the_card_and_prices_it_at_the_bus_rate() {
        let mut counts = [[0u64; FIELDS]; 6];
        // 2 frames: buffers on the card are not charged; PC buffers 12 MB distinct, windows 24 MB distinct.
        counts[0][FRESH_BYTES] = 500_000_000;
        counts[1][FRESH_BYTES] = 12_000_000;
        counts[1][FRESH] = 40;
        counts[1][BIND_BYTES] = 30_000_000;
        counts[4][FRESH_BYTES] = 24_000_000;
        counts[4][BIND_BYTES] = 60_000_000;
        counts[4][WRITE_BYTES] = 6_000_000;
        let text = describe(&counts, 2.0);
        // (12 + 24) / 2 = 18 MB a frame distinct: 18e6 / 6e9 = 3 ms.
        assert!(
            text.contains("Off the card: 18.0 MB distinct = 3.0 ms"),
            "{text}"
        );
        // (30 + 60) / 2 = 45 MB in binds: 7.5 ms.
        assert!(text.contains("45.0 MB in all binds = 7.5 ms"), "{text}");
        // 6 / 2 = 3 MB written: 0.5 ms.
        assert!(
            text.contains("declared there 3.0 MB = 0.5 ms")
                || text.contains("there 3.0 MB = 0.5 ms"),
            "{text}"
        );
        assert!(
            text.contains("buffers in the PC's memory 6.0 MB in 20 ranges (15.0 MB in 0 binds)"),
            "{text}"
        );
    }

    #[test]
    fn counts_are_taken_once_and_off_counts_nothing() {
        // Off in the test process (no VICTORY_BUS_USE): nothing is counted.
        bind(
            Class {
                window: true,
                place: Place::Pc,
            },
            4096,
            true,
        );
        write(
            Class {
                window: true,
                place: Place::Pc,
            },
            4096,
        );
        if !on() {
            assert!(take().iter().all(|c| c.iter().all(|&v| v == 0)));
        }
    }
}

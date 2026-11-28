//! A thread's memory of the textures the title placed in memory, so that the list threads do not take the one lock of the
//! table of placed textures ([`crate::resource::texture_at`]) for each placed view of each draw (`VICTORY_PLACED_CACHE`).
//!
//! `texture_at(address, description)` is asked for every view of a texture the title placed (not made as an object), by the
//! eight threads that translate lists, each time through one mutex and a search of a map by (address, fourteen words).
//! What it answers does not change: a placed texture's resource is made once, put in the map, kept for the run and never
//! taken out. So a thread that was answered once may answer the same ask itself, from a table of 512 slots in pairs by a
//! hash of the ask, with nothing to invalidate. (An ask that is not answered, a buffer's or one the host refused, is not remembered.)

/// A thread's slots.
const SLOTS: usize = 512;

/// What a slot holds: the address and the description as asked, and the resource (0: none).
type Slot = (u64, [u32; 14], usize);

/// The answers a thread was given.
pub(crate) struct Recent {
    slots: Vec<Slot>,
}

impl Recent {
    pub(crate) const fn new() -> Recent {
        Recent { slots: Vec::new() }
    }

    /// The slot of an ask: a hash of the address and the eight words after the first two that tell textures apart (the
    /// rest is compared), four independent products.
    fn at(address: u64, desc: &[u32; 14]) -> usize {
        let pair = |i: usize| u64::from(desc[i]) << 32 | u64::from(desc[i + 1]);
        let h = address.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ pair(2).wrapping_mul(0xff51_afd7_ed55_8ccd)
            ^ pair(4).wrapping_mul(0xc4ce_b9fe_1a85_ec53)
            ^ pair(6).wrapping_mul(0x2545_f491_4f6c_dd1d)
            ^ pair(8).wrapping_mul(0x9fb2_1c65_1e98_df25);
        ((h ^ h >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 40) as usize % SLOTS
    }

    /// The resource this thread was answered for the ask, if it was and it was the same ask: it is in one of the two
    /// slots of its pair.
    #[inline]
    pub(crate) fn get(&self, address: u64, desc: &[u32; 14]) -> Option<usize> {
        let first = Self::at(address, desc);
        [first, first ^ 1].into_iter().find_map(|at| {
            let &(a, d, resource) = self.slots.get(at)?;
            (resource != 0 && a == address && d == *desc).then_some(resource)
        })
    }

    /// The ask was answered with `resource` (not 0). It takes the first slot of its pair; what that held goes to the
    /// second (and what the second held is let go).
    pub(crate) fn put(&mut self, address: u64, desc: &[u32; 14], resource: usize) {
        if resource == 0 {
            return;
        }
        if self.slots.is_empty() {
            self.slots = vec![(0, [0; 14], 0); SLOTS];
        }
        let first = Self::at(address, desc);
        let second = first ^ 1;
        let is = |slot: &Slot| slot.2 != 0 && slot.0 == address && slot.1 == *desc;
        let held = self.slots[first];
        // What the first held, if it is another ask, goes to the second (the second's own goes); if it is this ask or
        // nothing, the second holds no copy of this ask.
        if held.2 != 0 && !is(&held) {
            self.slots[second] = held;
        } else if is(&self.slots[second]) {
            self.slots[second] = (0, [0; 14], 0);
        }
        self.slots[first] = (address, *desc, resource);
    }
}

thread_local! {
    static RECENT: std::cell::RefCell<Recent> = const { std::cell::RefCell::new(Recent::new()) };
}

/// Whether the threads answer from their own memory (`VICTORY_PLACED_CACHE`, on unless `=0`; the A/B flips it at any
/// instant: both answers are the resource of the map).
#[cfg(windows)]
pub(crate) fn on() -> bool {
    crate::ab::live_value!("VICTORY_PLACED_CACHE", bool, crate::ab::unless_zero)
}

/// This thread's answer for the ask.
#[cfg(windows)]
pub(crate) fn get(address: u64, desc: &[u32; 14]) -> Option<usize> {
    RECENT.with(|r| r.borrow().get(address, desc))
}

/// This thread was answered `resource` for the ask.
#[cfg(windows)]
pub(crate) fn put(address: u64, desc: &[u32; 14], resource: usize) {
    RECENT.with(|r| r.borrow_mut().put(address, desc, resource));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// What the map of placed textures does, as far as the cache can see: answers an ask with the resource it was
    /// first given, and makes one for an ask it has not seen. The cache in front of it gives the same answers and
    /// reaches the map less.
    #[test]
    fn the_cache_answers_what_the_map_answers() {
        let mut map: BTreeMap<(u64, [u32; 14]), usize> = BTreeMap::new();
        let mut made = 0usize;
        let mut recent = Recent::new();
        let (mut maps, mut asks) = (0u32, 0u32);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // 300 textures, asked for 100,000 times in a mix: some are asked with another word in the filler places.
        let textures: Vec<(u64, [u32; 14])> = (0..300u64)
            .map(|i| {
                let mut d = [0u32; 14];
                for (k, w) in d.iter_mut().enumerate() {
                    *w = (next() >> 20) as u32 ^ (k as u32);
                }
                (0x1000_0000 + i * 0x1_0000, d)
            })
            .collect();
        for _ in 0..100_000 {
            let (address, mut desc) = textures[(next() % 300) as usize];
            if next() % 5 == 0 {
                desc[1] ^= next() as u32;
            }
            asks += 1;
            // The reference: the map.
            let by_map = *map.entry((address, desc)).or_insert_with(|| {
                made += 1;
                made * 16
            });
            let by_cache = match recent.get(address, &desc) {
                Some(r) => r,
                None => {
                    maps += 1;
                    let r = map[&(address, desc)];
                    recent.put(address, &desc, r);
                    r
                }
            };
            assert_eq!(by_cache, by_map);
        }
        // (A fifth of the asks are new ones, each in the slots of its texture's pair: they all miss and push out.)
        assert!(maps < asks * 3 / 4, "{maps} of {asks} asks reached the map");
    }

    /// Asks that are fewer than the slots mostly stay: 120 textures in 256 pairs reach the map a few times each at most.
    #[test]
    fn what_fits_stays() {
        let mut recent = Recent::new();
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let textures: Vec<(u64, [u32; 14])> = (0..120u64)
            .map(|i| {
                let mut d = [0u32; 14];
                for w in d.iter_mut() {
                    *w = (next() >> 20) as u32;
                }
                (0x3000_0000 + i * 0x2_0000, d)
            })
            .collect();
        let (mut maps, mut asks) = (0u32, 0u32);
        for _ in 0..50_000 {
            let (address, desc) = textures[(next() % 120) as usize];
            asks += 1;
            match recent.get(address, &desc) {
                Some(r) => assert_eq!(r, address as usize ^ 0x55),
                None => {
                    maps += 1;
                    recent.put(address, &desc, address as usize ^ 0x55);
                }
            }
        }
        assert!(maps < asks / 5, "{maps} of {asks} asks reached the map");
    }

    /// An ask that was not answered is not kept, and a slot taken by another ask is the other's.
    #[test]
    fn a_slot_answers_only_the_ask_that_filled_it() {
        let mut recent = Recent::new();
        let d = [7u32; 14];
        assert_eq!(recent.get(0x1000, &d), None);
        recent.put(0x1000, &d, 0);
        assert_eq!(recent.get(0x1000, &d), None);
        recent.put(0x1000, &d, 48);
        assert_eq!(recent.get(0x1000, &d), Some(48));
        // Another address or another word of the description is another ask, in this slot or not.
        assert_eq!(recent.get(0x2000, &d), None);
        let mut e = d;
        e[13] = 8;
        assert_eq!(recent.get(0x1000, &e), None);
        // Filling every slot with other asks leaves each answering for itself.
        for i in 0..4096u64 {
            let mut x = d;
            x[3] = i as u32;
            recent.put(0x4000 + i * 0x100, &x, 1000 + i as usize);
        }
        for i in 0..4096u64 {
            let mut x = d;
            x[3] = i as u32;
            if let Some(r) = recent.get(0x4000 + i * 0x100, &x) {
                assert_eq!(r, 1000 + i as usize);
            }
        }
    }

    /// An ask for a placed texture by the mutex and the map, and by a thread's own table, on one thread and on four (an
    /// ignored test, the `bench_list2` input of the CI).
    #[test]
    #[ignore = "benchmark (build.yml bench_list2)"]
    fn list2_bench_placed() {
        use std::sync::Mutex;
        let mut map: BTreeMap<(u64, [u32; 14]), usize> = BTreeMap::new();
        let textures: Vec<(u64, [u32; 14])> = (0..200u64)
            .map(|i| {
                let mut d = [0u32; 14];
                for (k, w) in d.iter_mut().enumerate() {
                    *w = (i as u32)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(k as u32 * 7919);
                }
                (0x2000_0000 + i * 0x4_0000, d)
            })
            .collect();
        for (i, t) in textures.iter().enumerate() {
            map.insert(*t, 16 * (i + 1));
        }
        let map = Mutex::new(map);
        for threads in [1usize, 4] {
            let mut best = [f64::MAX; 2];
            for _ in 0..7 {
                for way in 0..2 {
                    let t = std::time::Instant::now();
                    let sum: usize = std::thread::scope(|sc| {
                        (0..threads)
                            .map(|n| {
                                let (textures, map) = (&textures, &map);
                                sc.spawn(move || {
                                    let mut recent = Recent::new();
                                    let mut sum = 0usize;
                                    for round in 0..2_000 {
                                        for (address, desc) in
                                            textures.iter().cycle().skip(n * 13 + round).take(200)
                                        {
                                            let r = if way == 0 {
                                                *map.lock()
                                                    .unwrap()
                                                    .get(&(*address, *desc))
                                                    .expect("there")
                                            } else {
                                                match recent.get(*address, desc) {
                                                    Some(r) => r,
                                                    None => {
                                                        let r = *map
                                                            .lock()
                                                            .unwrap()
                                                            .get(&(*address, *desc))
                                                            .expect("there");
                                                        recent.put(*address, desc, r);
                                                        r
                                                    }
                                                }
                                            };
                                            sum += r;
                                        }
                                    }
                                    sum
                                })
                            })
                            .collect::<Vec<_>>()
                            .into_iter()
                            .map(|h| h.join().expect("a thread"))
                            .sum()
                    });
                    std::hint::black_box(sum);
                    best[way] = best[way]
                        .min(t.elapsed().as_secs_f64() * 1e9 / (threads * 2_000 * 200) as f64);
                }
            }
            println!(
                "list2_bench_placed: {threads} thread(s), ns an ask: mutex and map {:.1}, thread's table {:.1}",
                best[0], best[1]
            );
        }
    }
}

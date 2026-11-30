//! Who is making what: a thing a table holds is made by one thread at a time, with the table's lock let go.
//!
//! A table that is read by every recording thread and made to grow by the one that finds a thing missing used to be
//! locked for the whole making (a resource of the card, a buffer in the PC's memory: tens of microseconds to several
//! milliseconds, longer with the card at its budget), and every other asker of the table, of any other thing, waited
//! for it. The maker takes a claim on the thing's key instead, lets the table go, makes it, takes the table again to
//! put it in; whoever asks for the same key meanwhile waits for the claim and then looks in the table (the same as
//! `shadow::MAKING`, which does this for the title's buffers).

use std::sync::{Condvar, Mutex};

/// Whether the tables made to grow by one thread are made with their lock let go (`VICTORY_LOCK_ASIDE`, on unless `=0` since integ51): the loose
/// windows of shadow memory, the staging buffers of textures, the placed textures, the copies of views' own bytes
/// (`shadow::exact`) and the blocks of the texture pool (`pool::take_aside`). May change while the title runs
/// (`VICTORY_AB`): each asker decides for itself, and an asker that makes a thing under the lock while another makes
/// it aside finds the place taken when it comes to put it there and lets its own go.
pub(crate) fn aside() -> bool {
    crate::ab::live_flag_bundle!("VICTORY_LOCK_ASIDE")
}

pub(crate) struct Claims {
    keys: Mutex<Vec<(u64, u64)>>,
    done: Condvar,
}

/// A claim on a key, given back when it is dropped however the making ended.
pub(crate) struct Claim<'a>(&'a Claims, (u64, u64));

impl Claims {
    pub(crate) const fn new() -> Claims {
        Claims { keys: Mutex::new(Vec::new()), done: Condvar::new() }
    }

    /// The claim on `key`, if nobody is making it. If somebody is, `release` runs (what the maker might need is
    /// given up: the table's lock), this waits until the maker is done, and the answer is `None`: the thing is in
    /// the table to be found, or the asker looks again and makes it.
    pub(crate) fn claim(&self, key: (u64, u64), release: impl FnOnce()) -> Option<Claim<'_>> {
        let mut keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
        if keys.contains(&key) {
            release();
            while keys.contains(&key) {
                keys = self.done.wait(keys).unwrap_or_else(|e| e.into_inner());
            }
            return None;
        }
        keys.push(key);
        Some(Claim(self, key))
    }
}

/// `key` found in a table, or made with the table's lock let go and put in it: the pattern of every table this module
/// serves, in one place. `lock` takes the table; `find` looks for the thing (and notes the ask); `make` makes it (the
/// slow part: the lock is not held, only the claim on `key`); `put` puts it in the table and gives what the table
/// holds. A thing made while another asker made the same under the lock (the switch changed meanwhile) is let go
/// of for the one that is there, and `make` is not called for a key that somebody is making: that asker waits for
/// the maker, and finds the thing in the table.
pub(crate) fn find_or_make<G, M, T>(
    claims: &Claims,
    key: (u64, u64),
    lock: impl Fn() -> G,
    find: impl Fn(&mut M) -> Option<T>,
    make: impl FnOnce() -> Option<T>,
    put: impl FnOnce(&mut M, T) -> T,
) -> Option<T>
where
    G: std::ops::DerefMut<Target = M>,
{
    let mut guard = lock();
    loop {
        if let Some(found) = find(&mut *guard) {
            return Some(found);
        }
        let mut held = Some(guard);
        let Some(_claim) = claims.claim(key, || drop(held.take())) else {
            // (The maker is done: look again, with the table.)
            guard = lock();
            continue;
        };
        drop(held);
        let made = make()?;
        let mut guard = lock();
        if let Some(found) = find(&mut *guard) {
            // Made under the lock by an asker that did not make it aside: that one stays, this is let go of with
            // the lock free.
            drop(guard);
            drop(made);
            return Some(found);
        }
        return Some(put(&mut *guard, made));
    }
}

impl Claims {
    /// The claim on `key` if nobody is making it, else `None` at once (nothing is waited for).
    pub(crate) fn try_claim(&self, key: (u64, u64)) -> Option<Claim<'_>> {
        let mut keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
        if keys.contains(&key) {
            return None;
        }
        keys.push(key);
        Some(Claim(self, key))
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0.keys.lock().unwrap_or_else(|e| e.into_inner()).retain(|k| *k != self.1);
        self.0.done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    /// The table is not held while a thing is made: another key is found and made meanwhile, and a key that is being
    /// made is made once however many ask for it.
    #[test]
    fn find_or_make_leaves_the_table_free_for_the_other_keys() {
        use std::collections::BTreeMap;
        static CLAIMS: Claims = Claims::new();
        static TABLE: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
        static MADE: AtomicUsize = AtomicUsize::new(0);
        static MAKING: AtomicUsize = AtomicUsize::new(0);
        static FREE_MEANWHILE: AtomicUsize = AtomicUsize::new(0);
        TABLE.lock().unwrap().insert(100, 100);
        let ask = |key: u64| {
            find_or_make(
                &CLAIMS,
                (key, 0),
                || TABLE.lock().unwrap(),
                |m: &mut BTreeMap<u64, u64>| m.get(&key).copied(),
                || {
                    MADE.fetch_add(1, SeqCst);
                    MAKING.store(1, SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(150));
                    MAKING.store(0, SeqCst);
                    Some(key * 2)
                },
                |m: &mut BTreeMap<u64, u64>, v| {
                    m.insert(key, v);
                    v
                },
            )
        };
        std::thread::scope(|s| {
            let slow: Vec<_> = (0..4).map(|_| s.spawn(move || ask(7))).collect();
            // While key 7 is made (150 ms), the table answers for the thing that is there, in a few ms.
            while MAKING.load(SeqCst) == 0 {
                std::thread::yield_now();
            }
            let began = std::time::Instant::now();
            assert_eq!(ask(100), Some(100));
            assert!(began.elapsed() < std::time::Duration::from_millis(100), "the table was held while a thing was made");
            FREE_MEANWHILE.fetch_add(MAKING.load(SeqCst), SeqCst);
            for t in slow {
                assert_eq!(t.join().unwrap(), Some(14));
            }
        });
        assert_eq!(MADE.load(SeqCst), 1, "a key made twice");
        assert_eq!(FREE_MEANWHILE.load(SeqCst), 1, "the answer came after the making");
    }

    /// A thing put in the table by an asker that made it under the lock while this one made it aside is the one that
    /// stays; this one's is let go of.
    #[test]
    fn find_or_make_keeps_the_thing_that_got_there_first() {
        static CLAIMS: Claims = Claims::new();
        static TABLE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let got = find_or_make(
            &CLAIMS,
            (1, 0),
            || TABLE.lock().unwrap(),
            |m: &mut Vec<u64>| m.first().copied(),
            || {
                // (Another asker, making under the lock, is quicker.)
                TABLE.lock().unwrap().push(11);
                Some(22)
            },
            |m: &mut Vec<u64>, v| {
                m.push(v);
                v
            },
        );
        assert_eq!(got, Some(11));
        assert_eq!(TABLE.lock().unwrap().len(), 1);
        // A key that cannot be made leaves the table as it was and the claim given back.
        let none = find_or_make(&CLAIMS, (2, 0), || TABLE.lock().unwrap(), |_: &mut Vec<u64>| None::<u64>, || None, |_: &mut Vec<u64>, v| v);
        assert_eq!(none, None);
        assert!(CLAIMS.claim((2, 0), || {}).is_some());
    }

    /// Many threads ask for the same few keys: each is made once, and every asker finds it made.
    #[test]
    fn a_key_is_made_once_whoever_asks() {
        static CLAIMS: Claims = Claims::new();
        static TABLE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
        static MADE: AtomicUsize = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..8u64 {
                s.spawn(move || {
                    for round in 0..200u64 {
                        let key = (round % 5, 0);
                        loop {
                            let table = TABLE.lock().unwrap();
                            if table.contains(&key) {
                                break;
                            }
                            let mut held = Some(table);
                            let Some(_claim) = CLAIMS.claim(key, || drop(held.take())) else {
                                continue;
                            };
                            drop(held);
                            // Made with the table free.
                            MADE.fetch_add(1, SeqCst);
                            std::thread::sleep(std::time::Duration::from_micros(200 + t));
                            TABLE.lock().unwrap().push(key);
                            break;
                        }
                    }
                });
            }
        });
        assert_eq!(MADE.load(SeqCst), 5, "a key made twice");
        assert_eq!(TABLE.lock().unwrap().len(), 5);
    }
}

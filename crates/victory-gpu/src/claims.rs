//! Who is making what: a thing a table holds is made by one thread at a time, with the table's lock let go.
//!
//! A table that is read by every recording thread and made to grow by the one that finds a thing missing used to be
//! locked for the whole making (a resource of the card, a buffer in the PC's memory: tens of microseconds to several
//! milliseconds, longer with the card at its budget), and every other asker of the table, of any other thing, waited
//! for it. The maker takes a claim on the thing's key instead, lets the table go, makes it, takes the table again to
//! put it in; whoever asks for the same key meanwhile waits for the claim and then looks in the table (the same as
//! `shadow::MAKING`, which does this for the title's buffers).

use std::sync::{Condvar, Mutex};

/// Whether the tables made to grow by one thread are made with their lock let go (`VICTORY_LOCK_ASIDE=1`): the loose
/// windows of shadow memory, the staging buffers of textures, the placed textures. May change while the title runs
/// (`VICTORY_AB`): each asker decides for itself, and an asker that makes a thing under the lock while another makes
/// it aside finds the place taken when it comes to put it there and lets its own go.
pub(crate) fn aside() -> bool {
    crate::ab::live_flag!("VICTORY_LOCK_ASIDE")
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

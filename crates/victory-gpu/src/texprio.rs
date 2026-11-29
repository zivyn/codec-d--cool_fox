//! `VICTORY_TEX_ONSCREEN=1` (TEXUP2): the textures picked by index that matter now are made first.
//!
//! The texture pass serves the slots that were looked at before first and the others newest and oldest in turns
//! (`TextureQueue::due`): a scene's backlog of 12,000 slots is drained in the order the title wrote them, and the
//! character in the shot waits in it like the street behind it. Two things are known on the CPU about a slot that
//! say it matters:
//! - its view's first level dropped since the pass last saw it (the title streamed finer levels in and wrote a new
//!   view: the resident level of a face goes from 3 to 2, 1, 0): the finer levels are what the picture lacks;
//! - the shaders were seen to sample its texture lately (`VICTORY_LOD_FEEDBACK=1`, `crate::lodfeed::seen_within`).
//! Such slots go first (the arrivals, then the ones seen), the rest keep their order, and their textures are noted as
//! read lately (`Tiled::note_sampled`): the card gives their levels as it does a texture a draw reads through a table
//! (`crate::priority`: first in the queue for levels that waited for room, and the room a hot texture is given), where
//! a texture picked by index was never anything but "unknown".

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the pass puts the slots that matter first (`VICTORY_TEX_ONSCREEN`; on by default since integ46f, `=0` turns it
/// off unless `VICTORY_ROOM_PRIO` is on, which implies it; read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // `VICTORY_ROOM_PRIO` (ROOM2) needs these signals of what is on screen.
        #[cfg(windows)]
        let implied = crate::roomprio::on();
        #[cfg(not(windows))]
        let implied = false;
        on_of(implied, std::env::var_os("VICTORY_TEX_ONSCREEN").as_deref())
    })
}

/// [`on`] for what the room priority is (`implied`) and the text of the variable (`None`: not set).
fn on_of(implied: bool, text: Option<&std::ffi::OsStr>) -> bool {
    implied || crate::ab::on_unless_zero(text)
}

/// Since the start: passes that ordered, slots put first for a level that arrived, slots put first for being seen.
pub(crate) static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The first level each slot's view showed when the pass last looked at it.
static FIRST: Mutex<Option<HashMap<u32, u8>>> = Mutex::new(None);

/// Notes that the pass looked at `slot`, whose view starts at level `first`.
pub(crate) fn note_first(slot: u32, first: u32) {
    let mut map = FIRST.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if map.len() > 1 << 18 {
        map.clear();
    }
    map.insert(slot, first.min(255) as u8);
}

/// Whether the view of `slot` starts at a finer level (a lower number) than when the pass last looked at it.
pub(crate) fn arrived(slot: u32, first: u32) -> bool {
    FIRST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&slot))
        .is_some_and(|&was| first < u32::from(was))
}

/// The order of a slot: 0 a level arrived, 1 seen sampled, 2 the rest.
pub(crate) fn rank(arrived: bool, seen: bool) -> u8 {
    if arrived {
        0
    } else if seen {
        1
    } else {
        2
    }
}

/// Puts the slots that matter first in `due` (a stable order: the rest keep theirs); `ask` says of a slot whether a
/// level arrived and whether it was seen. Returns the slots put first.
pub(crate) fn order(due: &mut [(u32, u64)], ask: impl Fn(u32) -> (bool, bool)) -> HashSet<u32> {
    let mut first = HashSet::new();
    let ranks: Vec<u8> = due
        .iter()
        .map(|&(slot, _)| {
            let (arrived, seen) = ask(slot);
            let rank = rank(arrived, seen);
            if rank < 2 {
                first.insert(slot);
                STATS[usize::from(rank) + 1].fetch_add(1, Relaxed);
            }
            rank
        })
        .collect();
    STATS[0].fetch_add(1, Relaxed);
    if first.is_empty() {
        return first;
    }
    let mut keyed: Vec<(u8, (u32, u64))> = ranks.into_iter().zip(due.iter().copied()).collect();
    keyed.sort_by_key(|&(rank, _)| rank);
    for (place, (_, slot)) in due.iter_mut().zip(keyed) {
        *place = slot;
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    /// `VICTORY_TEX_ONSCREEN` is on unless its variable is `0`, and the room priority implies it (integ46f).
    #[test]
    fn the_slots_that_matter_go_first_by_default_and_not_with_zero() {
        assert!(on_of(false, None));
        assert!(on_of(false, Some(OsStr::new("1"))));
        assert!(!on_of(false, Some(OsStr::new("0"))));
        assert!(on_of(true, Some(OsStr::new("0"))), "VICTORY_ROOM_PRIO implies it");
        if std::env::var_os("VICTORY_TEX_ONSCREEN").is_none() && std::env::var_os("VICTORY_ROOM_PRIO").is_none() {
            assert!(on());
        }
    }

    #[test]
    fn slots_whose_level_arrived_go_first_then_the_seen_and_the_rest_keep_their_order() {
        let mut due: Vec<(u32, u64)> = (0..8).map(|slot| (slot, u64::from(slot) + 100)).collect();
        let first = order(&mut due, |slot| (slot == 6, slot == 3 || slot == 5));
        let slots: Vec<u32> = due.iter().map(|d| d.0).collect();
        assert_eq!(slots, vec![6, 3, 5, 0, 1, 2, 4, 7]);
        assert_eq!(first, HashSet::from([6, 3, 5]));
        // The writes travel with their slots.
        assert!(
            due.iter()
                .all(|&(slot, write)| write == u64::from(slot) + 100)
        );
    }

    #[test]
    fn nothing_seen_changes_no_order() {
        let mut due: Vec<(u32, u64)> = (0..5).map(|slot| (slot * 3, 1)).collect();
        let before = due.clone();
        assert!(order(&mut due, |_| (false, false)).is_empty());
        assert_eq!(due, before);
    }

    #[test]
    fn a_level_arrives_when_the_first_level_drops() {
        note_first(900_001, 3);
        assert!(!arrived(900_001, 3));
        assert!(!arrived(900_001, 4));
        assert!(arrived(900_001, 2));
        assert!(!arrived(900_002, 0), "a slot never seen has no arrival");
        note_first(900_001, 0);
        assert!(!arrived(900_001, 0));
    }
}

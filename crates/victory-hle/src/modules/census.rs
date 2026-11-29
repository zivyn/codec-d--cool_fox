//! A count of the console services a title calls, for the log.
//!
//! The services that succeed quietly (a user, a licence, an event, a
//! screenshot) leave nothing in a run's log, so nobody could tell which of
//! them a title uses, how often, or whether it asks for something we refuse.
//! Each service call notes itself here: the first call of a kind is logged at
//! info level, then the 2nd, 4th, 8th... (so a call made every frame is a
//! few lines for a whole run), as `service call area=... what=... count=N`.
//! Names the title chooses itself (game events) are counted per name, up to
//! [`MAX_NAMES`] distinct ones.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// Distinct names per area (events): the rest is counted under `(other)`.
pub const MAX_NAMES: usize = 64;

static COUNTS: Mutex<BTreeMap<(&'static str, String), u64>> = Mutex::new(BTreeMap::new());

/// Counts one call of `what` in `area`; logs when the count is a power of two.
pub fn note(area: &'static str, what: &str) {
    let count = bump(area, what);
    if count.is_power_of_two() {
        tracing::info!(area, what, count, "service call");
    }
}

fn bump(area: &'static str, what: &str) -> u64 {
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let known = counts.contains_key(&(area, what.to_owned()));
    let what = if known || counts.keys().filter(|(a, _)| *a == area).count() < MAX_NAMES {
        what
    } else {
        "(other)"
    };
    let count = counts.entry((area, what.to_owned())).or_insert(0);
    *count += 1;
    *count
}

/// Every counted call: (area, what, count), in name order.
pub fn summary() -> Vec<(&'static str, String, u64)> {
    COUNTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|((area, what), count)| (*area, what.clone(), *count))
        .collect()
}

/// The count of one kind of call.
pub fn count(area: &'static str, what: &str) -> u64 {
    COUNTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(area, what.to_owned()))
        .copied()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_counted_per_area_and_kind() {
        assert_eq!(count("census-test", "a"), 0);
        for _ in 0..5 {
            note("census-test", "a");
        }
        note("census-test", "b");
        assert_eq!(count("census-test", "a"), 5);
        assert_eq!(count("census-test", "b"), 1);
        assert_eq!(count("census-test-other", "a"), 0);
        let all = summary();
        assert!(
            all.iter()
                .any(|(a, w, c)| *a == "census-test" && w == "a" && *c == 5)
        );
    }

    #[test]
    fn a_title_that_names_too_many_things_is_counted_as_other() {
        for i in 0..MAX_NAMES + 10 {
            note("census-names", &format!("event-{i}"));
        }
        let names = summary()
            .iter()
            .filter(|(a, _, _)| *a == "census-names")
            .count();
        assert_eq!(names, MAX_NAMES + 1);
        assert_eq!(count("census-names", "(other)"), 10);
        // A name already known keeps its own count.
        note("census-names", "event-0");
        assert_eq!(count("census-names", "event-0"), 2);
    }
}

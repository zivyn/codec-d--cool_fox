//! `VICTORY_PLACE=8`, reserve: a whole physical core for the lane (`victory-submit`), chosen so that nothing the title
//! has pinned can reach it.
//!
//! Why a mode of its own. Modes 2 to 6 give the lane the core it was last seen on. The title pins its eight job workers
//! to console cores 0 to 7 with `SetThreadGroupAffinity` (mask `0xff`), which on a 6 core / 12 thread host are logical
//! processors 0 to 7, cores 0 to 3, and a hard affinity mask is "respected above any conflicting CPU Set assignment"
//! (Microsoft's CPU Sets page). A lane core inside that range is a core those workers (priority `HIGHEST`, the lane's
//! own level under `VICTORY_LANE_HIGH`) may be forced onto whenever the soft default sets of the process are not honored:
//! the lane then waits a quantum behind an equal priority thread, which is time off the processor that no stamp calls a
//! wait. A core outside every pin of the title (here cores 4 and 5, logical 8 to 11) cannot be reached that way at all,
//! so the reservation holds whatever the scheduler does with soft hints.
//!
//! What the plan is (a pure function of the machine and of the masks the title's threads have, [`plan`]):
//! - the lane's core: no thread's pin may fit inside it (a thread that can only run on the lane's processors cannot be
//!   kept off them), not the first core (where the system's interrupts land), the fewest pinned threads that touch it, the
//!   core the lane had before when that is as good (it does not move for nothing), else the highest;
//! - the lane's own set is both logical processors of the core (it may take either; the other stands idle: nothing else is
//!   given it) and every other thread without a set of its own, the title's TIME_CRITICAL worker and our merge pool,
//!   landing and helpers among them, has the default set of the process: every logical processor but those two;
//! - the others keep at least [`crate::place::LEAST_REST`] logical processors, or there is no reservation.
//!
//! With `VICTORY_RESERVE_TC` on (live) one thing more: the title's one TIME_CRITICAL thread that runs a whole core (priority
//! 15, 0.8 of a core or more: in TITLE6-D1 the job worker 18152, 101 ms of every 110, woke on processors 0 to 2, where the
//! four threads the title pinned to processors 0 to 3 were ready for a processor a third of the time) is given one logical
//! processor of its own, [`park`], chosen as the lane's core is (outside the pins, not the first core) and taken out of the
//! default set of the others, so nothing it preempts is a thread the title pinned or a thread of ours. The others lose that
//! processor and gain the ones it left.
//!
//! What the mode does not do: it lowers no priority and gives no thread but the lane a set of its own (the lane is at
//! `HIGHEST` with it, as in modes 1 to 6: not below the title's workers, below its TIME_CRITICAL ones, so audio is never
//! kept waiting by it). A thread of the title that is ready and has run nothing for two looks in a row ends the
//! reservation for ten ticks (`place::Starve`): the render and present threads are never held for it.

use crate::place::{Core, LEAST_REST};
use crate::sched::CpuSet;

/// The masks of the threads that the title pinned: those that name some processors and not all of them.
pub(crate) fn pinned(masks: impl IntoIterator<Item = u64>, all: u64) -> Vec<u64> {
    masks
        .into_iter()
        .filter(|m| m & all != 0 && m & all != all)
        .map(|m| m & all)
        .collect()
}

/// The processors of the machine as a mask of logical processor numbers.
pub(crate) fn all_mask(topo: &[Core]) -> u64 {
    topo.iter().fold(0u64, |m, c| m | mask_of(c))
}

/// The processors of core `index` as a mask (0: there is no such core).
pub(crate) fn core_mask(topo: &[Core], index: u8) -> u64 {
    topo.iter()
        .filter(|c| c.index == index)
        .fold(0u64, |m, c| m | mask_of(c))
}

fn mask_of(core: &Core) -> u64 {
    core.sets
        .iter()
        .filter(|s| s.logical < 64)
        .fold(0u64, |m, s| m | 1u64 << s.logical)
}

/// What the plan asks of the machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reservation {
    pub core: u8,
    /// The lane's own set: every logical processor of the core.
    pub lane: Vec<u32>,
    /// What every other thread without a set of its own runs on.
    pub rest: Vec<u32>,
    /// Pinned threads whose mask touches the core (they keep the rest of their mask).
    pub touched: usize,
    /// Pinned threads whose mask fits inside the core (nothing can keep them off it).
    pub captured: usize,
}

/// How bad a core is for the lane: pinned threads that cannot leave it, whether it is the first, pinned threads that touch it.
fn key(core: &Core, first: u8, pins: &[u64]) -> (usize, bool, usize) {
    let m = mask_of(core);
    let captured = pins.iter().filter(|p| **p & !m == 0).count();
    let touched = pins.iter().filter(|p| **p & m != 0).count();
    (captured, core.index == first, touched)
}

/// The reservation for a machine whose threads have `pins` (see [`pinned`]); `hint` is the core the lane had. `None`: fewer
/// than three cores, or the others would be left with fewer than [`LEAST_REST`] logical processors (half of them on a small
/// machine).
pub(crate) fn plan(topo: &[Core], pins: &[u64], hint: Option<u8>) -> Option<Reservation> {
    if topo.len() < 3 {
        return None;
    }
    let first = topo.first()?.index;
    let best = topo.iter().min_by(|a, b| {
        key(a, first, pins)
            .cmp(&key(b, first, pins))
            // (Equal: the higher one.)
            .then(b.index.cmp(&a.index))
    })?;
    let best_key = key(best, first, pins);
    // The core it had stays when it is as good as the best.
    let chosen = hint
        .and_then(|h| topo.iter().find(|c| c.index == h))
        .filter(|c| key(c, first, pins) == best_key)
        .unwrap_or(best);
    let rest: Vec<u32> = topo
        .iter()
        .filter(|c| c.index != chosen.index)
        .flat_map(Core::ids)
        .collect();
    let logical: usize = topo.iter().map(|c| c.sets.len()).sum();
    if rest.len() < LEAST_REST.min(logical / 2) {
        return None;
    }
    let (captured, _, touched) = key(chosen, first, pins);
    Some(Reservation {
        core: chosen.index,
        lane: chosen.ids(),
        rest,
        touched,
        captured,
    })
}

/// The logical processor for the title's TIME_CRITICAL thread, `hint` being the one it had (an id of the sets): a processor
/// of a core other than the lane's, judged as [`plan`] judges a core but one processor at a time (pinned threads that fit
/// inside it, whether its core is the first, pinned threads that touch it), the core it had while as good, else the
/// highest core's first processor. `None` when the others would be left with fewer than [`LEAST_REST`] processors.
pub(crate) fn park(
    topo: &[Core],
    pins: &[u64],
    lane: &Reservation,
    hint: Option<u32>,
) -> Option<u32> {
    let first = topo.first()?.index;
    let key = |c: &Core, s: &CpuSet| {
        let m = 1u64 << (s.logical & 63);
        let captured = pins.iter().filter(|p| **p & !m == 0).count();
        let touched = pins.iter().filter(|p| **p & m != 0).count();
        (captured, c.index == first, touched)
    };
    // From the last core to the first, each core's processors in order: the first of equal ones is the last core's first.
    let candidates: Vec<(&Core, &CpuSet)> = topo
        .iter()
        .rev()
        .filter(|c| c.index != lane.core)
        .flat_map(|c| c.sets.iter().map(move |s| (c, s)))
        .collect();
    let best = candidates.iter().min_by_key(|(c, s)| key(c, s))?;
    let best_key = key(best.0, best.1);
    let chosen = hint
        .and_then(|h| candidates.iter().find(|(_, s)| s.id == h))
        .filter(|(c, s)| key(c, s) == best_key)
        .unwrap_or(best);
    let logical: usize = topo.iter().map(|c| c.sets.len()).sum();
    if lane.rest.len().saturating_sub(1) < LEAST_REST.min(logical / 2) {
        return None;
    }
    Some(chosen.1.id)
}

/// How many looks of a thread (`seen[l]` on logical processor `l`, as `place::note_cpu` counts them) were on the processors of
/// `core`.
pub(crate) fn seen_on(topo: &[Core], core: u8, seen: &[u32]) -> u32 {
    topo.iter()
        .filter(|c| c.index == core)
        .flat_map(|c| c.sets.iter())
        .filter_map(|s| seen.get(usize::from(s.logical)))
        .sum()
}

/// The plan as a line: the lane's core and processors, and what the title's pins do to it.
pub(crate) fn describe(topo: &[Core], plan: &Reservation, pins: &[u64]) -> String {
    let logical: Vec<String> = topo
        .iter()
        .filter(|c| c.index == plan.core)
        .flat_map(|c| c.sets.iter().map(|s| s.logical.to_string()))
        .collect();
    let mut masks: Vec<(u64, usize)> = Vec::new();
    for p in pins {
        match masks.iter_mut().find(|m| m.0 == *p) {
            Some(m) => m.1 += 1,
            None => masks.push((*p, 1)),
        }
    }
    masks.sort_unstable();
    let pins_text: Vec<String> = masks.iter().map(|(m, n)| format!("{n} x {m:#x}")).collect();
    format!(
        "the lane has core {} (logical {}) to itself, the others {} logical processors; {} pinned title threads touch it, {} cannot leave it; the title's pins: {}",
        plan.core,
        logical.join("+"),
        plan.rest.len(),
        plan.touched,
        plan.captured,
        if pins_text.is_empty() {
            "none".to_string()
        } else {
            pins_text.join(", ")
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::place::{PhysCore, topology};
    use crate::sched::CpuSet;

    /// Twelve logical processors of six cores (2k and 2k+1 are core k), ids that are not their positions.
    fn topo6() -> Vec<Core> {
        let sets: Vec<CpuSet> = (0..12u8)
            .map(|l| CpuSet {
                id: 256 + u32::from(l),
                logical: l,
                core: l / 2,
            })
            .collect();
        let cores: Vec<PhysCore> = (0..6)
            .map(|k| PhysCore {
                mask: 0b11 << (2 * k),
                smt: true,
                efficiency: 0,
            })
            .collect();
        topology(&sets, &cores)
    }

    /// What the title does on this machine (the TITLE6-D1 run): eight job workers pinned to processors 0 to 7, four more
    /// to 0 to 3 (the ideal-processor group), and the rest with the whole machine.
    fn title_pins(topo: &[Core]) -> Vec<u64> {
        let all = all_mask(topo);
        let mut masks = vec![0xffu64; 8];
        masks.extend([0xfu64, 0xf, 0x7, 0x7]);
        masks.extend([0xfffu64; 20]);
        pinned(masks, all)
    }

    #[test]
    fn a_mask_is_a_pin_when_it_names_some_processors_and_not_all() {
        let all = 0xfff;
        assert_eq!(
            pinned([0xfff, 0xff, 0, 0x1000, 0x3fff, 0xf], all),
            [0xff, 0xf]
        );
        assert!(pinned([0xfffu64, 0xfff], all).is_empty());
        // Bits the machine does not have are not part of a mask.
        assert_eq!(pinned([0x1f00u64], all), [0xf00]);
    }

    #[test]
    fn the_lane_gets_the_last_core_outside_the_pins_of_the_title() {
        let t = topo6();
        let pins = title_pins(&t);
        assert_eq!(pins.len(), 12);
        let p = plan(&t, &pins, None).unwrap();
        assert_eq!(p.core, 5);
        assert_eq!(
            p.lane,
            [256 + 10, 256 + 11],
            "both logical processors are the lane's"
        );
        assert_eq!(p.rest.len(), 10);
        assert!(
            p.rest.iter().all(|id| !p.lane.contains(id)),
            "nobody else has either"
        );
        assert_eq!((p.touched, p.captured), (0, 0));
    }

    #[test]
    fn the_core_it_had_stays_while_it_is_as_good_and_moves_when_it_is_not() {
        let t = topo6();
        let pins = title_pins(&t);
        // Core 4 is as free of pins as core 5: the lane stays.
        assert_eq!(plan(&t, &pins, Some(4)).unwrap().core, 4);
        assert_eq!(plan(&t, &pins, Some(5)).unwrap().core, 5);
        // Core 1 is in the workers' range, core 0 is the first: it moves to the last free one.
        assert_eq!(plan(&t, &pins, Some(1)).unwrap().core, 5);
        assert_eq!(plan(&t, &pins, Some(0)).unwrap().core, 5);
        // A core that does not exist is not a hint.
        assert_eq!(plan(&t, &pins, Some(40)).unwrap().core, 5);
    }

    #[test]
    fn no_pin_means_the_last_core_and_nothing_pinned_fits_inside_the_lanes_core() {
        let t = topo6();
        assert_eq!(plan(&t, &[], None).unwrap().core, 5);
        assert_eq!(plan(&t, &[], Some(2)).unwrap().core, 2);
        // One thread that can only run on core 5's two processors: the lane is not given that core.
        let p = plan(&t, &[0xc00], None).unwrap();
        assert_eq!((p.core, p.captured), (4, 0));
        // A thread on one processor of core 4 as well: a thread that fits inside a core cannot be kept off it, so cores 4
        // and 5 both come after every core that has none, and the highest of those is core 3.
        let p = plan(&t, &[0xc00, 0x100], None).unwrap();
        assert_eq!((p.core, p.captured), (3, 0));
        // Every core has a thread that fits in it: the fewest of them, and the last of those.
        let all_fit: Vec<u64> = (0..6).map(|k| 0b11u64 << (2 * k)).collect();
        let p = plan(&t, &all_fit, None).unwrap();
        assert_eq!(p.core, 5);
        assert_eq!(p.captured, 1);
    }

    #[test]
    fn the_first_core_is_the_lanes_only_when_nothing_else_is_as_good() {
        let t = topo6();
        // Core 0 has no thread that fits inside it, every other core has one: a thread that cannot leave the lane's core is
        // worse than the interrupts of the first core, so the first core it is.
        let pins: Vec<u64> = (1..6).map(|k| 0b11u64 << (2 * k)).collect();
        assert_eq!(plan(&t, &pins, None).unwrap().core, 0);
        // The same with one core free of the pins and not the first: that one.
        let pins: Vec<u64> = (2..6).map(|k| 0b11u64 << (2 * k)).collect();
        assert_eq!(plan(&t, &pins, None).unwrap().core, 1);
    }

    #[test]
    fn a_machine_too_small_is_left_alone() {
        let t = topo6();
        assert_eq!(plan(&t[..2], &[], None), None);
        assert_eq!(plan(&[], &[], None), None);
        // Three cores of two processors: the lane takes one, the others have four.
        assert_eq!(plan(&t[..3], &[], None).unwrap().rest.len(), 4);
        // Three cores without a second processor: two left, half of three is one: fine.
        let plain: Vec<Core> = (0..3u8)
            .map(|k| Core {
                index: k,
                sets: vec![CpuSet {
                    id: u32::from(k),
                    logical: k,
                    core: k,
                }],
            })
            .collect();
        let p = plan(&plain, &[], None).unwrap();
        assert_eq!((p.core, p.rest.len()), (2, 2));
    }

    /// Whatever the title pins and wherever the lane was: the others always have at least four logical processors, no
    /// processor is the lane's and another's, and every processor of the machine is somebody's.
    #[test]
    fn nothing_is_given_twice_and_the_others_always_have_room() {
        let t = topo6();
        let all = all_mask(&t);
        let shapes: [&[u64]; 6] = [
            &[],
            &[0xff; 8],
            &[0xc00],
            &[0x3, 0xc, 0x30, 0xc0, 0x300, 0xc00],
            &[0x1],
            &[0xffe],
        ];
        for pins in shapes {
            let pins = pinned(pins.iter().copied(), all);
            for hint in std::iter::once(None).chain((0..7).map(Some)) {
                let p = plan(&t, &pins, hint).unwrap();
                assert!(p.rest.len() >= LEAST_REST, "{pins:x?} {hint:?}");
                let mut every: Vec<u32> = p.lane.iter().chain(&p.rest).copied().collect();
                every.sort_unstable();
                let mut expected: Vec<u32> = t.iter().flat_map(Core::ids).collect();
                expected.sort_unstable();
                assert_eq!(every, expected, "{pins:x?} {hint:?}");
                // The title's pins never leave the title without a processor it may use: each pinned thread keeps one in the rest.
                for m in &pins {
                    let rest_mask = t
                        .iter()
                        .filter(|c| p.rest.iter().any(|id| c.ids().contains(id)))
                        .fold(0u64, |a, c| a | mask_of(c));
                    if p.captured == 0 {
                        assert_ne!(
                            m & rest_mask,
                            0,
                            "{pins:x?} {hint:?}: a pinned thread is left without a processor"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_time_critical_thread_gets_one_processor_outside_the_pins_and_the_lanes_core() {
        let t = topo6();
        let pins = title_pins(&t);
        let lane = plan(&t, &pins, None).unwrap();
        assert_eq!(lane.core, 5);
        // Core 4's first processor (logical 8, id 264): outside the workers' range, not the lane's core, not the first core.
        assert_eq!(park(&t, &pins, &lane, None), Some(256 + 8));
        // Where it was stays while it is as good (core 4's second processor), and moves when it is not (processor 1 is
        // touched by the eight workers).
        assert_eq!(park(&t, &pins, &lane, Some(256 + 9)), Some(256 + 9));
        assert_eq!(park(&t, &pins, &lane, Some(256 + 1)), Some(256 + 8));
        // Never one of the lane's processors, whatever it asked for.
        assert_eq!(park(&t, &pins, &lane, Some(256 + 10)), Some(256 + 8));
        // A thread that fits inside processor 8 is not given processor 8: the next one that nothing is pinned to.
        let one = pinned([0x100u64], all_mask(&t));
        let lane = plan(&t, &one, None).unwrap();
        assert_eq!(park(&t, &one, &lane, None), Some(256 + 9));
        // Three cores of two (the smallest machine that is planned): the lane has one core, the thread one processor and the
        // others three, half of the machine, which is what they are always left with at least.
        let small = &t[..3];
        let lane = plan(small, &[], None).unwrap();
        let id = park(small, &[], &lane, None).unwrap();
        assert!(!lane.lane.contains(&id) && lane.rest.contains(&id));
        assert_eq!(lane.rest.len() - 1, 3);
    }

    #[test]
    fn the_looks_on_the_lanes_core_are_counted_over_both_processors() {
        let t = topo6();
        let mut seen = [0u32; 32];
        seen[10] = 3;
        seen[11] = 4;
        seen[9] = 100;
        assert_eq!(seen_on(&t, 5, &seen), 7);
        assert_eq!(seen_on(&t, 4, &seen), 100);
        assert_eq!(seen_on(&t, 9, &seen), 0);
        // A table shorter than the processors' numbers counts what it has.
        assert_eq!(seen_on(&t, 5, &seen[..11]), 3);
    }

    #[test]
    fn the_line_says_the_core_the_processors_and_the_pins() {
        let t = topo6();
        let pins = title_pins(&t);
        let p = plan(&t, &pins, None).unwrap();
        let text = describe(&t, &p, &pins);
        assert!(text.contains("core 5 (logical 10+11)"), "{text}");
        assert!(text.contains("8 x 0xff"), "{text}");
        assert!(text.contains("0 pinned title threads touch it"), "{text}");
        assert!(describe(&t, &p, &[]).ends_with("none"));
    }
}

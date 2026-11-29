//! The title-first plan of `VICTORY_PLACE=7`: which logical processors each kind of thread may use so that the title's
//! latency-critical threads run on a core whose second logical processor is not running one of our busy threads.
//!
//! The machine this is for has 6 cores of 2 logical processors, busy 92-98 % of the time (SATUR1): a thread of the title
//! runs next to a busy sibling almost always, and on a core where both processors are busy each runs at 60-70 % of its
//! speed (TITLE3: 8-15 ms of the title's own frame). The console gives the title 7 cores of its own. The plan takes what
//! this machine can spare without leaving anything of ours without processors:
//!
//! | who | gets | why |
//! |---|---|---|
//! | the critical title threads (the busiest ones, K of them, and the thread that presents) | the pool: the first logical processor of each of K cores | one processor of a core each, and the thread that wakes takes whichever of them is free |
//! | the heavy threads of ours (list translators, pipeline pool, the helpers the lane waits for) | every core except the lane's and the K title cores | they never share a core with a critical title thread |
//! | the second processor of each of the K title cores | left to the title's other threads and to the light threads of ours (`rest`), not to the heavy ones | a sibling that nothing heavy uses |
//! | the lane | both processors of one core (while it is on the path) | its sibling is idle |
//! | everything else (the title's other ~25 threads, light threads of ours) | all processors but the lane's | the process default, as the other modes |
//!
//! The sets are the system's soft hints (CPU sets): a thread that has none of its processors free may run elsewhere, so
//! nothing starves; the plan only decides where the scheduler looks first. [`plan`] gives `Err(reason)` when the machine
//! cannot hold it (fewer than three cores, no second processor on any core, or the heavy threads would be left with fewer
//! than [`LEAST_HEAVY`] processors, in which case K shrinks first), and [`validate`] is what the tests (and the placer at
//! each plan) hold every plan to.

use crate::place::Core;

/// The fewest logical processors the heavy threads of ours keep (K shrinks before this does).
pub(crate) const LEAST_HEAVY: usize = 4;
/// The fewest logical processors the process default keeps.
pub(crate) const LEAST_REST: usize = 4;

/// Who gets which processor sets (CPU set ids).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The lane's core and both of its processors (none: the lane is not given a core and runs on `rest`).
    pub lane: Option<(u8, Vec<u32>)>,
    /// The cores of the title pool, in the order they were given.
    pub fast_cores: Vec<u8>,
    /// The pool of the critical title threads: the first processor of each of those cores.
    pub fast: Vec<u32>,
    /// The other processors of those cores: not for the heavy threads.
    pub quiet: Vec<u32>,
    /// What the heavy threads of ours run on.
    pub heavy: Vec<u32>,
    /// What every other thread runs on (the process default): everything but the lane's core.
    pub rest: Vec<u32>,
}

fn ids_of(core: &Core) -> impl Iterator<Item = u32> + '_ {
    core.sets.iter().map(|s| s.id)
}

/// The plan for `want` critical title threads. `lane_core` is where the lane was last seen; `lane_own` says whether it has
/// a core to itself; `hints` are the cores the pool had before (kept while they still can be).
pub(crate) fn plan(
    topo: &[Core],
    want: usize,
    lane_core: Option<u8>,
    lane_own: bool,
    hints: &[u8],
) -> Result<Plan, String> {
    if topo.len() < 3 {
        return Err(format!("{} cores: fewer than three", topo.len()));
    }
    if !topo.iter().any(|c| c.sets.len() >= 2) {
        return Err(
            "no core has a second logical processor: there is no sibling to keep free".to_string(),
        );
    }
    let first = topo[0].index;
    let last = topo[topo.len() - 1].index;
    let lane = lane_own.then(|| {
        lane_core
            .filter(|c| *c != first && topo.iter().any(|t| t.index == *c))
            .unwrap_or(last)
    });
    // Cores with a sibling, not the first (where the interrupts land) and not the lane's, last core first.
    let candidates: Vec<u8> = topo
        .iter()
        .rev()
        .filter(|c| c.sets.len() >= 2 && c.index != first && Some(c.index) != lane)
        .map(|c| c.index)
        .collect();
    let heavy_of = |fast: &[u8]| -> Vec<u32> {
        topo.iter()
            .filter(|c| Some(c.index) != lane && !fast.contains(&c.index))
            .flat_map(ids_of)
            .collect()
    };
    let mut fast_cores: Vec<u8> = Vec::new();
    for h in hints {
        if fast_cores.len() < want && candidates.contains(h) && !fast_cores.contains(h) {
            fast_cores.push(*h);
        }
    }
    for c in &candidates {
        if fast_cores.len() >= want {
            break;
        }
        if !fast_cores.contains(c) {
            fast_cores.push(*c);
        }
    }
    // The pool shrinks before the heavy threads are left with too little.
    while !fast_cores.is_empty() && heavy_of(&fast_cores).len() < LEAST_HEAVY {
        fast_cores.pop();
    }
    let core = |index: u8| topo.iter().find(|c| c.index == index);
    let mut fast = Vec::new();
    let mut quiet = Vec::new();
    for c in &fast_cores {
        let c = core(*c).ok_or("a core of the plan is not in the machine")?;
        fast.push(c.sets[0].id);
        quiet.extend(c.sets[1..].iter().map(|s| s.id));
    }
    let lane_plan = match lane {
        Some(l) => Some((
            l,
            core(l)
                .ok_or("the lane's core is not in the machine")?
                .sets
                .iter()
                .map(|s| s.id)
                .collect(),
        )),
        None => None,
    };
    let rest: Vec<u32> = topo
        .iter()
        .filter(|c| Some(c.index) != lane)
        .flat_map(ids_of)
        .collect();
    let heavy = heavy_of(&fast_cores);
    let plan = Plan {
        lane: lane_plan,
        fast_cores,
        fast,
        quiet,
        heavy,
        rest,
    };
    validate(topo, &plan)?;
    Ok(plan)
}

/// What every plan must satisfy: no kind of thread is left without processors, the sets are the machine's own, a core is in
/// one role, and the heavy threads never share a core with the pool or the lane.
pub(crate) fn validate(topo: &[Core], plan: &Plan) -> Result<(), String> {
    let all: Vec<u32> = topo.iter().flat_map(ids_of).collect();
    let known = |ids: &[u32]| ids.iter().all(|i| all.contains(i));
    let unique = |ids: &[u32]| {
        let mut v = ids.to_vec();
        v.sort_unstable();
        v.dedup();
        v.len() == ids.len()
    };
    for (name, ids) in [
        ("fast", &plan.fast),
        ("quiet", &plan.quiet),
        ("heavy", &plan.heavy),
        ("rest", &plan.rest),
    ] {
        if !known(ids) || !unique(ids) {
            return Err(format!(
                "the {name} sets are not distinct processors of the machine"
            ));
        }
    }
    if plan.heavy.len() < LEAST_HEAVY {
        return Err(format!(
            "the heavy threads would have {} processors",
            plan.heavy.len()
        ));
    }
    if plan.rest.len() < LEAST_REST {
        return Err(format!(
            "the others would have {} processors",
            plan.rest.len()
        ));
    }
    if plan.fast.len() != plan.fast_cores.len() {
        return Err("the pool has one processor for each of its cores".to_string());
    }
    if plan.fast.iter().any(|i| plan.heavy.contains(i))
        || plan.quiet.iter().any(|i| plan.heavy.contains(i))
    {
        return Err("a heavy thread shares a core with the title pool".to_string());
    }
    if plan
        .fast
        .iter()
        .chain(&plan.quiet)
        .any(|i| !plan.rest.contains(i))
    {
        return Err("the title cores are not open to the process default".to_string());
    }
    if let Some((core, ids)) = &plan.lane {
        if ids.is_empty() || !known(ids) {
            return Err("the lane has no processor".to_string());
        }
        if plan.fast_cores.contains(core) {
            return Err("the lane's core is in the title pool".to_string());
        }
        for (name, set) in [
            ("fast", &plan.fast),
            ("quiet", &plan.quiet),
            ("heavy", &plan.heavy),
            ("rest", &plan.rest),
        ] {
            if set.iter().any(|i| ids.contains(i)) {
                return Err(format!("the lane's core is shared with the {name} set"));
            }
        }
    }
    if !unique(
        &plan
            .fast_cores
            .iter()
            .map(|c| u32::from(*c))
            .collect::<Vec<_>>(),
    ) {
        return Err("a core is in the pool twice".to_string());
    }
    if let Some(first) = topo.first()
        && plan.fast_cores.contains(&first.index)
    {
        return Err("the first core (the interrupts) is in the pool".to_string());
    }
    // Every processor of a pool core is the pool's or quiet.
    for c in &plan.fast_cores {
        let Some(core) = topo.iter().find(|t| t.index == *c) else {
            return Err("a pool core is not in the machine".to_string());
        };
        if ids_of(core).any(|i| !plan.fast.contains(&i) && !plan.quiet.contains(&i)) {
            return Err("a processor of a pool core is in no role".to_string());
        }
    }
    Ok(())
}

/// Whether the lane keeps a core to itself at this look: `policy` 0 never, 2 always, 1 while the lane is on the path (its
/// processor time, in cores, is above `KEEP` once it had the core, above `TAKE` to get it; between, it stays as it was).
pub(crate) fn lane_keeps_core(had: bool, lane_cores: f64, policy: u8) -> bool {
    const KEEP: f64 = 0.30;
    const TAKE: f64 = 0.40;
    match policy {
        0 => false,
        2 => true,
        _ => {
            if had {
                lane_cores >= KEEP
            } else {
                lane_cores >= TAKE
            }
        }
    }
}

/// The logical processor numbers of some set ids, as text (`8,6`).
fn logicals(topo: &[Core], ids: &[u32]) -> String {
    let v: Vec<String> = ids
        .iter()
        .filter_map(|id| {
            topo.iter()
                .flat_map(|c| c.sets.iter())
                .find(|s| s.id == *id)
                .map(|s| s.logical.to_string())
        })
        .collect();
    if v.is_empty() {
        "-".to_string()
    } else {
        v.join(",")
    }
}

/// The plan in words, with logical processor numbers (for the log).
pub(crate) fn describe(topo: &[Core], plan: &Plan) -> String {
    format!(
        "lane {}; title pool on cores {:?} (processors {}, their siblings {} kept off the heavy threads); heavy threads of ours on {} processors ({}); the others on {} ({})",
        plan.lane.as_ref().map_or(
            "shares the others' processors".to_string(),
            |(c, ids)| format!("has core {c} (processors {})", logicals(topo, ids))
        ),
        plan.fast_cores,
        logicals(topo, &plan.fast),
        logicals(topo, &plan.quiet),
        plan.heavy.len(),
        logicals(topo, &plan.heavy),
        plan.rest.len(),
        logicals(topo, &plan.rest),
    )
}

/// The machine in words: each core and its logical processors.
pub(crate) fn describe_machine(topo: &[Core]) -> String {
    let v: Vec<String> = topo
        .iter()
        .map(|c| {
            format!(
                "core {}: {}",
                c.index,
                logicals(topo, &c.sets.iter().map(|s| s.id).collect::<Vec<_>>())
            )
        })
        .collect();
    format!(
        "{} cores, {} logical processors ({})",
        topo.len(),
        topo.iter().map(|c| c.sets.len()).sum::<usize>(),
        v.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::place::topology;
    use crate::sched::CpuSet;

    /// A machine of `cores` cores with `per` logical processors each; ids are not their positions.
    fn machine(cores: u8, per: u8) -> Vec<Core> {
        let sets: Vec<CpuSet> = (0..cores * per)
            .map(|l| CpuSet {
                id: 256 + u32::from(l),
                logical: l,
                core: l / per,
            })
            .collect();
        topology(&sets, &[])
    }

    fn ids(t: &[Core], cores: &[u8]) -> Vec<u32> {
        t.iter()
            .filter(|c| cores.contains(&c.index))
            .flat_map(|c| c.sets.iter().map(|s| s.id))
            .collect()
    }

    #[test]
    fn six_cores_of_twelve_give_the_title_two_cores_and_the_heavy_threads_six_processors() {
        let t = machine(6, 2);
        let p = plan(&t, 2, Some(5), true, &[]).unwrap();
        assert_eq!(p.lane, Some((5, ids(&t, &[5]))));
        assert_eq!(p.fast_cores, vec![4, 3]);
        assert_eq!(p.fast, vec![256 + 8, 256 + 6]);
        assert_eq!(p.quiet, vec![256 + 9, 256 + 7]);
        assert_eq!(p.heavy, ids(&t, &[0, 1, 2]));
        assert_eq!(p.rest, ids(&t, &[0, 1, 2, 3, 4]));
        assert!(validate(&t, &p).is_ok());
    }

    #[test]
    fn eight_cores_of_sixteen_can_give_the_title_four_cores() {
        let t = machine(8, 2);
        let p = plan(&t, 4, Some(7), true, &[]).unwrap();
        assert_eq!(p.fast_cores, vec![6, 5, 4, 3]);
        assert_eq!(p.heavy, ids(&t, &[0, 1, 2]));
        assert_eq!(p.rest.len(), 14);
        let p = plan(&t, 3, Some(2), true, &[]).unwrap();
        assert_eq!(
            p.lane.as_ref().unwrap().0,
            2,
            "the lane stays on the core it was on"
        );
        assert_eq!(p.fast_cores, vec![7, 6, 5]);
        assert!(
            p.heavy
                .iter()
                .all(|i| !p.fast.contains(i) && !p.quiet.contains(i))
        );
    }

    #[test]
    fn four_cores_of_eight_shrink_the_pool_before_the_heavy_threads_are_starved() {
        let t = machine(4, 2);
        // Two wanted: the first core, the lane's core and two more would leave the heavy threads two processors.
        let p = plan(&t, 2, None, true, &[]).unwrap();
        assert_eq!(p.fast_cores.len(), 1);
        assert_eq!(p.heavy.len(), 4);
        assert_eq!(p.rest.len(), 6);
        // The lane without a core: the pool may be bigger, the heavy threads still have four.
        let p = plan(&t, 3, None, false, &[]).unwrap();
        assert_eq!(p.lane, None);
        assert!(p.heavy.len() >= LEAST_HEAVY);
        assert_eq!(p.rest.len(), 8);
    }

    #[test]
    fn small_machines_and_machines_without_a_sibling_get_no_plan() {
        assert!(plan(&machine(2, 2), 1, None, true, &[]).is_err());
        assert!(plan(&[], 1, None, true, &[]).is_err());
        let plain = machine(8, 1);
        assert!(
            plan(&plain, 2, None, true, &[])
                .unwrap_err()
                .contains("sibling")
        );
        // Three cores of two: the lane's core, the first, one for the title would leave two processors: no pool, the rest as asked.
        let p = plan(&machine(3, 2), 2, None, true, &[]).unwrap();
        assert!(p.fast.is_empty() && p.quiet.is_empty());
        assert_eq!(p.heavy.len(), 4);
    }

    #[test]
    fn a_pool_core_is_kept_while_it_can_be_and_nothing_is_given_twice() {
        let t = machine(6, 2);
        let p = plan(&t, 2, Some(5), true, &[2, 4]).unwrap();
        assert_eq!(p.fast_cores, vec![2, 4]);
        // A hint that is the lane's core, the first core, a core that is not there or repeated is dropped.
        let p = plan(&t, 2, Some(5), true, &[5, 0, 9, 1, 1]).unwrap();
        assert_eq!(p.fast_cores, vec![1, 4]);
        // More hints than wanted: the first ones.
        let p = plan(&t, 1, Some(5), true, &[3, 2, 1]).unwrap();
        assert_eq!(p.fast_cores, vec![3]);
    }

    #[test]
    fn every_plan_of_every_machine_leaves_every_kind_of_thread_processors() {
        for (cores, per) in [
            (3u8, 2u8),
            (4, 2),
            (5, 2),
            (6, 2),
            (8, 2),
            (10, 2),
            (12, 2),
            (6, 4),
        ] {
            let t = machine(cores, per);
            for want in 0..=5 {
                for lane_own in [true, false] {
                    for lane_core in [None, Some(0), Some(cores - 1), Some(1), Some(200)] {
                        for hints in [vec![], vec![1u8, 2], vec![cores - 1, 0, 3]] {
                            let p = plan(&t, want, lane_core, lane_own, &hints)
                                .unwrap_or_else(|e| panic!("{cores}x{per} want {want}: {e}"));
                            validate(&t, &p).unwrap();
                            assert!(p.heavy.len() >= LEAST_HEAVY, "{cores}x{per}");
                            assert!(p.rest.len() >= LEAST_REST, "{cores}x{per}");
                            assert!(p.fast_cores.len() <= want);
                            assert_eq!(p.lane.is_some(), lane_own);
                            // The pool and the quiet siblings are open to the default, never to the heavy threads.
                            assert!(
                                p.fast
                                    .iter()
                                    .all(|i| p.rest.contains(i) && !p.heavy.contains(i))
                            );
                            // One processor of each pool core is the pool's and the others are quiet.
                            assert_eq!(
                                p.fast.len() + p.quiet.len(),
                                p.fast_cores.len() * usize::from(per)
                            );
                            // The first core never holds the pool.
                            assert!(!p.fast_cores.contains(&t[0].index));
                            // Every processor of the machine is somewhere: the lane's, the heavy threads', or in a pool core.
                            for id in t.iter().flat_map(ids_of) {
                                let lane_has = p.lane.as_ref().is_some_and(|l| l.1.contains(&id));
                                assert!(
                                    lane_has
                                        || p.heavy.contains(&id)
                                        || p.fast.contains(&id)
                                        || p.quiet.contains(&id),
                                    "{cores}x{per}: processor {id} is in no role"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_broken_plan_is_refused() {
        let t = machine(6, 2);
        let good = plan(&t, 2, Some(5), true, &[]).unwrap();
        let mut p = good.clone();
        p.heavy.push(p.fast[0]);
        assert!(validate(&t, &p).is_err());
        let mut p = good.clone();
        p.heavy = p.heavy[..2].to_vec();
        assert!(validate(&t, &p).unwrap_err().contains("heavy"));
        let mut p = good.clone();
        p.rest.clear();
        assert!(validate(&t, &p).is_err());
        let mut p = good.clone();
        p.lane = Some((5, vec![]));
        assert!(validate(&t, &p).unwrap_err().contains("lane"));
        let mut p = good.clone();
        p.fast_cores = vec![0, 3];
        assert!(validate(&t, &p).is_err());
        let mut p = good;
        p.heavy.push(9999);
        assert!(validate(&t, &p).is_err());
    }

    #[test]
    fn the_lane_keeps_its_core_while_it_is_on_the_path() {
        // Never, always, and by its processor time with the two thresholds apart (no flapping between them).
        assert!(!lane_keeps_core(true, 0.9, 0));
        assert!(lane_keeps_core(false, 0.0, 2));
        assert!(lane_keeps_core(false, 0.45, 1));
        assert!(!lane_keeps_core(false, 0.35, 1));
        assert!(lane_keeps_core(true, 0.35, 1));
        assert!(!lane_keeps_core(true, 0.25, 1));
    }

    #[test]
    fn the_plan_is_described_with_logical_processor_numbers() {
        let t = machine(6, 2);
        let p = plan(&t, 2, Some(5), true, &[]).unwrap();
        let text = describe(&t, &p);
        assert!(text.contains("has core 5 (processors 10,11)"), "{text}");
        assert!(text.contains("processors 8,6"), "{text}");
        assert!(text.contains("siblings 9,7"), "{text}");
        assert!(describe_machine(&t).starts_with("6 cores, 12 logical processors (core 0: 0,1;"));
    }
}

//! Loops whose trip count is a compile-time constant (`VICTORY_LOOP_CONST`).
//!
//! A loop of the title's compiler that counts in a scalar register (`s_mov_b32 s2, 0`, a few
//! `s_add_i32 s2, s2, 1` for the unrolled copies, `s_cmpk_eq_i32 s2, 0x400`, a branch back) goes
//! round a number of times the program itself fixes. The stage's iteration limit cuts such a loop
//! when its count is above the limit, and a lane that is cut leaves as killed: the draw writes
//! nothing. A loop that cannot run forever gains nothing from the cut, so the limit of one whose
//! count is proven is the count (plus one, for the iteration the guard counts before it looks).
//!
//! The proof is made on the IR's SSA form, by simulation: the loop's counter is a scalar phi at
//! the header whose entry value is a constant and whose every back-edge value is the phi plus
//! the same constant (through any chain of `s_mov`, `s_add`, `s_sub`, `s_addk`, `s_movk`); an
//! exit of the loop is a conditional branch on SCC that every path to a back edge passes, and
//! that SCC is a scalar compare of the counter plus a constant against a constant. The count is
//! the first iteration at which that exit is taken, with the arithmetic of the machine (32 bits,
//! wrapping, signed or unsigned as the compare says). A loop for which any step cannot be shown
//! has no entry: it keeps its stage's limit.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Exit, Inst, Program, Reg, Value};

/// The most iterations looked for: a loop of more is not proven (and a limit this high is
/// never set: `VICTORY_LOOP_CONST_CAP` is at most this).
pub(super) const MAX_TRIPS: u32 = 1 << 16;

/// What the rule makes of a loop's limit: `(limit, raised)` where `raised` is whether the loop's
/// proven count is over `base` (the limit without the rule), and `limit` is what is used: the
/// count plus one when the rule is `on` and the count is within `cap`, else `base`.
pub(super) fn limit_with_rule(base: u32, trips: Option<u32>, on: bool, cap: u32) -> (u32, bool) {
    match trips {
        Some(n) if n > base => (if on && n <= cap { n + 1 } else { base }, true),
        _ => (base, false),
    }
}

/// A value as far as the proof follows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    /// A constant.
    K(u32),
    /// The counter (the header's phi) plus a constant.
    L(u32),
}

struct Facts<'a> {
    p: &'a Program,
    /// The instruction that wrote each value: (block, index).
    written: HashMap<Value, (usize, usize)>,
}

impl<'a> Facts<'a> {
    fn new(p: &'a Program, order: &[usize]) -> Self {
        let mut written = HashMap::new();
        for &b in order {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                for w in &inst.writes {
                    written.insert(w.1, (b, i));
                }
            }
        }
        Facts { p, written }
    }

    fn inst_of(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.written.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// What value `v` is: a constant, or the counter `counter` plus one.
    fn eval(&self, v: Value, counter: Value, depth: u32) -> Option<Ev> {
        if v == counter {
            return Some(Ev::L(0));
        }
        if depth == 0 {
            return None;
        }
        let inst = self.inst_of(v)?;
        // (a scalar register only: SCC and the vectors are not followed)
        if !matches!(inst.writes.iter().find(|w| w.1 == v)?.0, Reg::S(c) if c < 106) {
            return None;
        }
        let operand = |o: &Operand| self.operand(inst, o, counter, depth - 1);
        match (inst.name(), &inst.fields) {
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => operand(&src[0]),
            ("s_movk_i32", Fields::Sop { imm: Some(n), .. }) => {
                Some(Ev::K(*n as i16 as i32 as u32))
            }
            (
                "s_addk_i32",
                Fields::Sop {
                    imm: Some(n),
                    dst: Some(d),
                    ..
                },
            ) => add(operand(d)?, Ev::K(*n as i16 as i32 as u32)),
            ("s_add_u32" | "s_add_i32", Fields::Sop { src, .. }) if src.len() == 2 => {
                add(operand(&src[0])?, operand(&src[1])?)
            }
            ("s_sub_u32" | "s_sub_i32", Fields::Sop { src, .. }) if src.len() == 2 => {
                sub(operand(&src[0])?, operand(&src[1])?)
            }
            _ => None,
        }
    }

    /// The value of source operand `o` of `inst`.
    fn operand(&self, inst: &Inst, o: &Operand, counter: Value, depth: u32) -> Option<Ev> {
        match *o {
            Operand::Const(c) if (128..=192).contains(&c) => Some(Ev::K(u32::from(c) - 128)),
            Operand::Const(c) if (193..=208).contains(&c) => {
                Some(Ev::K((192 - i32::from(c)) as u32))
            }
            Operand::Literal(n) => Some(Ev::K(n)),
            Operand::Scalar { code, dwords: 1 } if code < 106 => {
                self.eval(inst.read(Reg::S(code))?, counter, depth)
            }
            _ => None,
        }
    }
}

fn add(a: Ev, b: Ev) -> Option<Ev> {
    match (a, b) {
        (Ev::K(x), Ev::K(y)) => Some(Ev::K(x.wrapping_add(y))),
        (Ev::L(x), Ev::K(y)) | (Ev::K(y), Ev::L(x)) => Some(Ev::L(x.wrapping_add(y))),
        (Ev::L(_), Ev::L(_)) => None,
    }
}

fn sub(a: Ev, b: Ev) -> Option<Ev> {
    match (a, b) {
        (Ev::K(x), Ev::K(y)) => Some(Ev::K(x.wrapping_sub(y))),
        (Ev::L(x), Ev::K(y)) => Some(Ev::L(x.wrapping_sub(y))),
        _ => None,
    }
}

/// The compare `name` (`s_cmp_*` or `s_cmpk_*`): its predicate and whether it is signed.
fn compare(name: &str) -> Option<(&str, bool)> {
    let rest = name
        .strip_prefix("s_cmpk_")
        .or_else(|| name.strip_prefix("s_cmp_"))?;
    let (pred, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    matches!(pred, "eq" | "lg" | "gt" | "ge" | "lt" | "le").then_some((pred, signed))
}

fn holds(pred: &str, signed: bool, a: u32, b: u32) -> bool {
    let (a, b) = if signed {
        (i64::from(a as i32), i64::from(b as i32))
    } else {
        (i64::from(a), i64::from(b))
    };
    match pred {
        "eq" => a == b,
        "lg" => a != b,
        "gt" => a > b,
        "ge" => a >= b,
        "lt" => a < b,
        _ => a <= b,
    }
}

/// Whether `inst` is one that a loop waits with or on: a coherent load, an atomic, a sleep, a
/// barrier, a cache invalidate. A loop with one is a spin or a hand-over between waves: its
/// round count is a bound the title's own data is meant to cut short, and it keeps the stage's.
fn waits(inst: &Inst) -> bool {
    let name = inst.name();
    let coherent = match &inst.fields {
        Fields::Buffer { cache, .. } | Fields::Flat { cache, .. } | Fields::Smem { cache, .. } => {
            cache.glc
        }
        _ => false,
    };
    coherent
        || name.contains("atomic")
        || matches!(
            name,
            "s_sleep" | "s_barrier" | "s_dcache_inv" | "s_dcache_wb"
        )
        || name.starts_with("buffer_gl")
        || (name.starts_with("ds_")
            && (name.contains("_rtn") || name.contains("cmpst") || name.contains("gws")))
}

/// The header executions of every loop of `p` whose count is proven constant, at most
/// [`MAX_TRIPS`], by the loop's header block. Only a loop that has no loop inside it and is in
/// none (limits of a nest multiply: an inner loop of 1000 rounds under an outer one cut at 128
/// is 128,000 a pixel), that is entered only through its header, and that has no wait in it.
pub(super) fn trips(p: &Program) -> HashMap<usize, u32> {
    let order = ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        rpo[b] = n;
    }
    let live = |b: usize| rpo[b] != usize::MAX;
    // Every loop: header, the back edges' blocks, the natural loop.
    let mut loops: Vec<(usize, Vec<usize>, HashSet<usize>)> = Vec::new();
    for &h in &order {
        let tails: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| live(q) && rpo[h] <= rpo[q])
            .collect();
        if tails.is_empty() {
            continue;
        }
        // (the natural loop: what reaches a back edge without passing the header)
        let mut body = HashSet::from([h]);
        let mut work = tails.clone();
        while let Some(n) = work.pop() {
            if body.insert(n) {
                work.extend(p.blocks[n].preds.iter().copied().filter(|&q| live(q)));
            }
        }
        loops.push((h, tails, body));
    }
    let mut out = HashMap::new();
    let mut facts: Option<Facts> = None;
    for (h, tails, body) in &loops {
        if p.blocks[*h].phis.is_empty() {
            continue;
        }
        // (no loop in it, none around it)
        if loops
            .iter()
            .any(|(o, _, ob)| o != h && (body.contains(o) || ob.contains(h)))
        {
            continue;
        }
        // (a block of the loop that is entered from outside it, other than the header: the flow
        // is not a natural loop)
        let entered = body.iter().any(|&n| {
            n != *h
                && p.blocks[n]
                    .preds
                    .iter()
                    .any(|&q| live(q) && !body.contains(&q))
        });
        if entered || body.iter().any(|&n| p.blocks[n].insts.iter().any(waits)) {
            continue;
        }
        let facts = facts.get_or_insert_with(|| Facts::new(p, &order));
        if let Some(n) = loop_trips(p, facts, *h, body, tails, &rpo) {
            out.insert(*h, n);
        }
    }
    out
}

/// The count of the loop with header `h`, if proven.
fn loop_trips(
    p: &Program,
    facts: &Facts,
    h: usize,
    body: &HashSet<usize>,
    tails: &[usize],
    rpo: &[usize],
) -> Option<u32> {
    let live = |b: usize| rpo[b] != usize::MAX;
    let header = &p.blocks[h];
    let mut best: Option<u32> = None;
    for phi in &header.phis {
        if !matches!(phi.reg, Reg::S(c) if c < 106) {
            continue;
        }
        // The counter: constant on entry (every way in), the same step on every back edge.
        let (mut start, mut step) = (None, None);
        let mut ok = true;
        for (i, &q) in header.preds.iter().enumerate() {
            if !live(q) {
                continue;
            }
            let Some(&arg) = phi.args.get(i) else {
                ok = false;
                break;
            };
            if rpo[h] <= rpo[q] {
                match facts.eval(arg, phi.value, 64) {
                    Some(Ev::L(k)) if step.is_none_or(|s| s == k) => step = Some(k),
                    _ => ok = false,
                }
            } else {
                match facts.eval(arg, phi.value, 64) {
                    Some(Ev::K(k)) if start.is_none_or(|s| s == k) => start = Some(k),
                    _ => ok = false,
                }
            }
        }
        let (Some(start), Some(step), true) = (start, step, ok) else {
            continue;
        };
        if step == 0 {
            continue;
        }
        for &e in body {
            if let Some(n) = exit_trips(p, facts, h, e, body, tails, phi.value, start, step) {
                best = Some(best.map_or(n, |b| b.min(n)));
            }
        }
    }
    best
}

/// The iteration at which block `e`, a block of the loop that leaves it on a branch of SCC, takes
/// its exit, for a counter `counter` that is `start` at the first iteration and goes up by `step`.
#[allow(clippy::too_many_arguments)]
fn exit_trips(
    p: &Program,
    facts: &Facts,
    h: usize,
    e: usize,
    body: &HashSet<usize>,
    tails: &[usize],
    counter: Value,
    start: u32,
    step: u32,
) -> Option<u32> {
    let Exit::Branch { taken, not_taken } = p.blocks[e].exit else {
        return None;
    };
    let (taken_out, not_taken_out) = (!body.contains(&taken), !body.contains(&not_taken));
    if taken_out == not_taken_out {
        return None;
    }
    let branch = p.blocks[e].insts.last()?;
    let scc1 = match branch.name() {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return None,
    };
    // Every round goes through `e` before a back edge, or a round could skip the test.
    if e != h {
        let mut seen = HashSet::from([h]);
        let mut work = vec![h];
        while let Some(n) = work.pop() {
            if tails.contains(&n) {
                return None;
            }
            for s in p.blocks[n].exit.successors() {
                if s != e && body.contains(&s) && seen.insert(s) {
                    work.push(s);
                }
            }
        }
    }
    let test = facts.inst_of(branch.read(Reg::Scc)?)?;
    let (pred, signed) = compare(test.name())?;
    let Fields::Sop { src, imm, .. } = &test.fields else {
        return None;
    };
    let operand = |o: &Operand| facts.operand(test, o, counter, 64);
    let (a, b) = match (src.as_slice(), imm) {
        ([a, b], None) => (operand(a)?, operand(b)?),
        ([a], Some(n)) => {
            let k = if signed {
                *n as i16 as i32 as u32
            } else {
                u32::from(*n)
            };
            (operand(a)?, Ev::K(k))
        }
        _ => return None,
    };
    // (the counter plus a constant against a constant, either way round)
    let (delta, constant, counter_first) = match (a, b) {
        (Ev::L(d), Ev::K(k)) => (d, k, true),
        (Ev::K(k), Ev::L(d)) => (d, k, false),
        _ => return None,
    };
    // The loop leaves when SCC is this.
    let leaves_on = if taken_out { scc1 } else { !scc1 };
    let mut c = start;
    for j in 1..=MAX_TRIPS {
        let x = c.wrapping_add(delta);
        let scc = if counter_first {
            holds(pred, signed, x, constant)
        } else {
            holds(pred, signed, constant, x)
        };
        if scc == leaves_on {
            return Some(j);
        }
        c = c.wrapping_add(step);
    }
    None
}

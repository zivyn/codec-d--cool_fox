//! The skips and early-outs `VICTORY_KEEP_LOOP_SKIPS` keeps over loops, taken by the whole wave
//! ([`Form::KeptSkipsWide`]): a wave with no lane left does not walk the loop (which ran to its
//! limit where its exit reads a lane that is off: DefragHeap, 7.8 ms of the frame), and the loop
//! is code every lane runs, so the two host waves exchange in it. Taken only where no branch of
//! the form can hang the thread group ([`super::wide_class`]): a group barrier under a branch that
//! the waves of a group may decide differently is how the device was lost.
//! The form is out unless `VICTORY_KEPT_SKIPS_WIDE=1` (the classes and the audit with memory reads
//! taken as alike), `=audited` (what the audit proves clean, nested loops with a barrier bounded),
//! `=strict`, `=classes` or `=all` (whatever the classes say). With any of them,
//! `VICTORY_KEPT_SKIPS_ONLY` names the programs the form is made for (fails closed: unset takes
//! none, `*` all): a program it does not name is not so much as tried, and is translated exactly
//! as with the switch off. `=audited` also takes only the shape of [`shape_gate`].

use super::form::{self, Mode};
use super::hang;
use super::wide_class;
use super::*;

/// Whether the program has skips or early-outs over loops that the switch keeps, and the wide form
/// of them is asked for.
pub(super) fn applicable(p: &ir::Program) -> bool {
    form::kept_skips_mode() != Mode::Off
        && named(super::lower::program_tag())
        && ir::keep_loop_skips()
        && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0")
        && (!ir::drop_early_outs_as(p, true).1.is_empty()
            || !ir::drop_skips_as(p, false, true).1.is_empty()
            || !ir::drop_skips_as(p, true, true).1.is_empty())
}

/// `VICTORY_KEPT_SKIPS_ONLY=<hex>[,<hex>...]`: only the programs whose container hash is one of
/// these (the seven hex digits of `#...` in the translate listing and in the audit's lines) take the
/// form, in every mode: the programs a pilot names, not a list the code keeps. The others are not
/// tried (they are translated as they are without the switch). **Unset, empty or mistyped: no
/// program** (the selection fails closed: a launcher that drops the variable, or a typo in its
/// name, leaves the switch with nothing to take); `*` is every program the mode takes, written out.
fn named(tag: u32) -> bool {
    selected_in(tag, only_list().as_deref())
}

/// The value of `VICTORY_KEPT_SKIPS_ONLY` (the tests of the form do not name their program: all
/// of them, unless a test says).
#[cfg(test)]
fn only_list() -> Option<String> {
    Some(TEST_ONLY.with_borrow(Clone::clone).unwrap_or_else(|| "*".to_string()))
}

/// The value of `VICTORY_KEPT_SKIPS_ONLY`; says once, if the switch is on without it, that no
/// program takes the form.
#[cfg(not(test))]
fn only_list() -> Option<String> {
    let only = std::env::var("VICTORY_KEPT_SKIPS_ONLY").ok();
    if only.as_deref().is_none_or(|o| o.trim().is_empty()) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!(
                "VICTORY_KEPT_SKIPS_WIDE is on and VICTORY_KEPT_SKIPS_ONLY is not set: no program takes the form (name programs by their seven hex digits, or `*` for every program the mode takes)"
            );
        });
    }
    only
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_KEPT_SKIPS_ONLY`, for its thread only (unset: every program, as the
    /// tests of the form do not name theirs).
    pub(super) static TEST_ONLY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// Whether the tests of this thread run with the shape gate of the audited form
    /// ([`shape_gate`]) on, as the title's programs do. Off: only the audit's own limit.
    pub(super) static TEST_GATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `VICTORY_KEPT_SKIPS_ONLY`'s value `only` (None: unset) selects the program with `tag`:
/// an entry of seven hex digits that is the program's (any case, spaces around the commas
/// allowed), or `*`. Anything else, an unset or empty list included, selects nothing: a shorter
/// entry is no prefix match (`0` would take a sixteenth of the corpus). Pure, for testing.
pub(super) fn selected_in(tag: u32, only: Option<&str>) -> bool {
    let Some(only) = only else { return false };
    let digits = format!("{:07x}", tag & 0x0FFF_FFFF);
    only.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .any(|p| p == "*" || (p.len() >= digits.len() && digits.starts_with(&p.to_ascii_lowercase())))
}

/// [`selected_in`] for the guard's `VICTORY_HANG_GUARD_ONLY`, where unset means every program
/// and the digits may be a prefix: the guard is a net, not the lever. Pure, for testing.
pub(super) fn named_in(tag: u32, only: Option<&str>) -> bool {
    let Some(only) = only else { return true };
    let digits = format!("{:07x}", tag & 0x0FFF_FFFF);
    only.split(',').map(str::trim).filter(|p| !p.is_empty()).any(|p| digits.starts_with(&p.to_ascii_lowercase()))
}

/// How many group barriers the shape of the first pilot has at most (the program with the most has
/// six: the others of its class have fewer).
const GATE_BARRIERS: usize = 6;

/// The shape the audited form is taken for, whatever the audit says and whatever the list names:
/// no loop that holds a group barrier (`barrier_nest == 0`: the loops of the program hold only the
/// waits of the two host waves of a console wave, a round of which is cheap and cannot part the
/// group), a group of whole console waves, the waits of the host waves present (a group of several
/// console waves: the shape the audit proves), and few group barriers, all of them outside loops.
/// Programs with a barrier in a loop (the nested retry loops, bounded by the form) are not in it.
pub(super) fn shape_gate(a: &super::bitcode::together::Audit, threads: u32) -> bool {
    #[cfg(test)]
    if !TEST_GATE.get() {
        return a.barrier_nest <= 2;
    }
    a.barrier_nest == 0 && threads != 0 && threads % 64 == 0 && a.waits > 0 && a.barriers <= GATE_BARRIERS
}

/// The program's translation with its kept skips wave-wide, if it lowers that way and every
/// branch is of class A or B; None for the forms the program has without the switch.
pub(super) fn attempt(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Option<Result<(HostShader, Option<u32>), ShaderError>> {
    let mode = form::kept_skips_mode();
    if mode == Mode::Off
        || !named(super::lower::program_tag())
        || !ir::keep_loop_skips()
        || std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "0")
    {
        return None;
    }
    let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
    let (early, early_kept) = ir::drop_early_outs_as(p, true);
    let (skips, skips_kept) = ir::drop_skips_as(p, false, true);
    let (deep, deep_kept) = if deep_on { ir::drop_skips_as(p, true, true) } else { (None, Vec::new()) };
    let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
    // (the program itself where nothing was left out: only the kept branches differ)
    for (program, kept) in [(early, early_kept), (skips, skips_kept), (deep, deep_kept)] {
        if kept.is_empty() {
            continue;
        }
        let base = program.as_ref().unwrap_or(p);
        hang::audit_from_now_on();
        // (the audited form bounds the loops that hold a barrier in a loop that holds one, so that
        // the audit's "no barrier a thread can miss" is not paid for in seconds: `hang::NESTED_LOOP_LIMIT`;
        // bounds the spins of the waits of the host waves; and notes every loop it cuts)
        hang::audited_form(mode == Mode::Audited);
        // (with the guard on, the form is audited as the program has it, and made again with the
        // guard's counters where the audit takes it)
        let guarded = hang::guard().is_some();
        hang::audit_without_the_guard(guarded);
        let r = widen_seeded(c, native, base, why, false, &kept);
        hang::audit_without_the_guard(false);
        hang::audited_form(false);
        hang::stop_auditing();
        if !done(&r) {
            continue;
        }
        let classes = wide_class::last();
        let threads = match native.io {
            crate::native::StageIo::Cs(cs) => cs.threads.iter().product::<u32>(),
            _ => 0,
        };
        // (the classes are an argument about the branches; the audit looks at the control flow
        // that was emitted: no group barrier may stand where some thread of the group can
        // fail to come, `Mode::Classes` leaves the audit out)
        let audit = hang::last_audit();
        let audited = match mode {
            Mode::Safe => audit.as_ref().is_none_or(|a| a.safe(true)),
            Mode::Strict => audit.as_ref().is_none_or(|a| a.safe(false) && a.nest <= 1),
            // (no barrier behind a branch that differs, or that reads memory: every thread of the
            // group passes each barrier the same number of times; loops with a barrier that waits
            // for the group nest two deep at most, the inner one bounded; the waits of the two
            // host waves of a console wave, cheap a round, nest as they do)
            // (and only the shape of `shape_gate`; a module the audit did not see, or that has no
            // wait of the host waves, is not in it)
            Mode::Audited => audit.as_ref().is_some_and(|a| a.safe(false) && shape_gate(a, threads)),
            _ => true,
        };
        let safe = mode == Mode::All || wide_class::safe(&classes) && audited;
        if why {
            eprintln!(
                "WAVE64-WIDE-CLASS ~{} #{:07x} threads={} {} audit({}) {}",
                code_digits(c),
                super::lower::program_tag() & 0x0FFF_FFFF,
                threads,
                wide_class::describe(&classes),
                audit.as_ref().map_or("no barriers".to_string(), |a| a.describe()),
                if safe { "taken" } else { "refused" }
            );
        }
        if safe {
            if guarded {
                hang::audited_form(mode == Mode::Audited);
                let with_guard = widen_seeded(c, native, base, why, false, &kept);
                hang::audited_form(false);
                if done(&with_guard) {
                    return Some(with_guard);
                }
                if why {
                    eprintln!("WAVE64-WIDE-CLASS ~{} the form did not lower with the guard's counters", code_digits(c));
                }
            }
            return Some(r);
        }
    }
    None
}

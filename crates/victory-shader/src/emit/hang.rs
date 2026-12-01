//! The hangs of the host GPU (a thread group that waits for threads that never come, or a loop
//! that runs to its limit with a group barrier in each round) and what the translation does
//! about them:
//!
//! - the audit of a finished module's group barriers ([`super::bitcode::together`]): which of
//!   them some thread of the group may not reach (`VICTORY_HANG_AUDIT=1` prints one line for each
//!   module that has barriers, the kept skips' wave-wide form is taken only if its modules pass);
//! - the guard (`VICTORY_HANG_GUARD`): a translation whose group barriers are counters in shared
//!   memory with a bounded wait, whose loops that wait are bounded, and whose waits and loops
//!   that give up leave a note in the faults buffer ([`HANG_NOTE`]) and end the thread, so that
//!   a program that would have hung the card ends instead, and the host says which one.

use std::cell::{Cell, RefCell};

use super::bitcode::together::Audit;

/// The notes of the guard: `HANG_NOTE | kind << 24 | the first five hex digits of the program's
/// hash << 4 | the site` (the barrier's or the loop's number, modulo 16). Above the notes of
/// [`super::PEEK_NOTE`] and below those of loops and of the host waves that gave up.
pub const HANG_NOTE: u32 = 0xD800_0000;

/// What a note of the guard says.
pub mod kind {
    /// A group barrier whose wait for the other waves ran out.
    pub const WAIT: u32 = 1;
    /// A wave that arrived at more barriers than the budget allows.
    pub const BUDGET: u32 = 2;
    /// A loop with a barrier in it that reached its (lowered) limit.
    pub const LOOP: u32 = 3;
    /// The host waves of a console wave that met by their own counters and gave up.
    pub const PAIR: u32 = 4;
}

/// The guard's settings, from `VICTORY_HANG_GUARD` (off if unset or `0`; `1` takes the defaults;
/// a number is how many rounds a wait lasts), `VICTORY_HANG_BUDGET` (barriers a wave may arrive
/// at) and `VICTORY_HANG_LOOP` (iterations of a loop with a barrier in it). Part of the
/// translation: the shader cache keys on all three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Guard {
    pub spins: u32,
    pub budget: u32,
    pub loops: u32,
}

impl Guard {
    /// (`loops` is the loop limit of a compute program: with the guard on a loop is cut where it
    /// would have been without it, so the guard changes no result by itself; `VICTORY_HANG_LOOP`
    /// below it is the way to make a loop with a barrier end sooner, and to see it in the log.)
    pub(super) const DEFAULT: Guard = Guard { spins: 1 << 18, budget: 1 << 16, loops: 1 << 12 };

    fn parse(guard: Option<&str>, budget: Option<&str>, loops: Option<&str>) -> Option<Guard> {
        let guard = guard?.trim();
        if guard.is_empty() || guard == "0" {
            return None;
        }
        let number = |s: Option<&str>| s.and_then(|s| s.trim().parse::<u32>().ok()).filter(|&n| n > 0);
        let d = Guard::DEFAULT;
        Some(Guard {
            spins: number(Some(guard)).filter(|&n| n >= 16).unwrap_or(d.spins),
            budget: number(budget).unwrap_or(d.budget),
            loops: number(loops).unwrap_or(d.loops),
        })
    }
}

/// The guard in force (`None`: the translation is what it was). With `VICTORY_HANG_GUARD_ONLY=<hash
/// digits>,...` only for the programs whose container hash starts with one of them (the digits of
/// `#...` in the translate listing), so that a pilot guards the programs it changed and nothing else.
pub(super) fn guard() -> Option<Guard> {
    if GUARD_OFF.get() {
        return None;
    }
    #[cfg(test)]
    if let Some(g) = TEST_GUARD.get() {
        return g;
    }
    static G: std::sync::OnceLock<Option<Guard>> = std::sync::OnceLock::new();
    static ONLY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let guard = (*G.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok();
        Guard::parse(var("VICTORY_HANG_GUARD").as_deref(), var("VICTORY_HANG_BUDGET").as_deref(), var("VICTORY_HANG_LOOP").as_deref())
    }))?;
    let only = ONLY.get_or_init(|| std::env::var("VICTORY_HANG_GUARD_ONLY").ok());
    super::kept_wide::named_in(super::lower::program_tag(), only.as_deref()).then_some(guard)
}

#[cfg(test)]
thread_local! {
    /// A test's guard, for its thread only (`Some(None)`: off whatever the environment says).
    pub(super) static TEST_GUARD: Cell<Option<Option<Guard>>> = const { Cell::new(None) };
    /// A test's bound of the waits of the audited form, for its thread only.
    pub(super) static TEST_PAIR_SPINS: Cell<Option<u32>> = const { Cell::new(None) };
    /// The last module this thread finished, as the tests of the control flow simulate it.
    pub(super) static TEST_MODULE: RefCell<Option<super::bitcode::Module>> = const { RefCell::new(None) };
}

/// The note the guard leaves: for the code and for the host's message.
pub(super) fn note(kind: u32, tag: u32, site: u32) -> u32 {
    // (the tag is `PAIR_NOTE | the first seven hex digits`: the first five of them)
    let digits = tag >> 8 & 0x000F_FFFF;
    HANG_NOTE | (kind & 7) << 24 | digits << 4 | (site & 15)
}

/// What a note says: kind, the first five hex digits of the program's hash, the site.
pub fn say(note: u32) -> (u32, u32, u32) {
    (note >> 24 & 7, note >> 4 & 0x000F_FFFF, note & 15)
}

/// How many times a loop that holds a group barrier and sits in another loop that holds one goes
/// round in the audited kept skips' form (`VICTORY_KEPT_SKIPS_WIDE=audited`), at most. Such an
/// inner loop is a retry (the lanes that failed a compare-and-swap go again, each round at least
/// one lane succeeds, so a console wave needs 64 rounds at the very most); a loop that ran to its
/// default limit in each round of another that does costs the square of the limit in barriers (a
/// loop of 4096 in a loop of 4096 is 16.7 million of them: seconds, a reset of the device).
pub const NESTED_LOOP_LIMIT: u32 = 64;

/// [`NESTED_LOOP_LIMIT`] for a group of `threads`: a retry loop needs a round for each thread of
/// the group at the very most, so a bigger group gets a bigger bound.
pub fn nested_loop_limit(threads: u32) -> u32 {
    threads.max(NESTED_LOOP_LIMIT)
}

/// How many times a half of a console wave asks for the other half's count before it gives up, in
/// the audited kept skips' form (`VICTORY_KEPT_SKIPS_PAIR_SPINS` names another number). A turn is an
/// LDS atomic and a wave vote; the time of the bound is what CT-a1 measures (`defrag5b.md`), not a
/// guess. It has to beat the longest stretch one half is away from a meeting while the other waits
/// (a walk of up to 4096 rounds) by a wide margin. What one dispatch can cost is
/// [`PAIR_GIVE_UPS_AUDITED`] bounds at the very most, not one bound for each meeting (78 waits in the
/// biggest program of the form), so the watchdog (2 s) is far if one bound takes ms: the worst case of
/// a dispatch is that many bounds in time, which is what to compute before naming a bigger number.
pub const PAIR_SPINS_AUDITED: u32 = 1 << 17;

/// How many waits of a half of a console wave may run their whole bound ([`PAIR_SPINS_AUDITED`]) and
/// give up in one dispatch, in the audited kept skips' form. After that many, each of its later
/// waits looks once and goes on (a partner that is gone for good then costs this many bounds and
/// one look for each meeting that is left, not a bound for each). A half that is only late comes
/// through the first of them with the meetings in phase: the give-up leaves the partner's count alone.
pub const PAIR_GIVE_UPS_AUDITED: u32 = 4;

/// The bound `VICTORY_KEPT_SKIPS_PAIR_SPINS` names (decimal or `0x` hex, 1024 to 2^24); the default
/// when it is unset or not a number. Pure, for testing.
pub(super) fn parse_pair_spins(value: Option<&str>) -> u32 {
    let n = value.map(str::trim).and_then(|v| match v.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    });
    n.map_or(PAIR_SPINS_AUDITED, |n| n.clamp(1 << 10, 1 << 24))
}

thread_local! {
    /// Whether the audited kept skips' form is being made on this thread: its nested loops with a
    /// group barrier are bounded ([`NESTED_LOOP_LIMIT`]), the waits of its host waves have the bound
    /// [`PAIR_SPINS_AUDITED`] (at most [`PAIR_GIVE_UPS_AUDITED`] of them run the whole bound in a dispatch; a give-up leaves the
    /// partner's count alone), and every loop it
    /// cuts at its limit leaves a note (as with `VICTORY_LOOP_NOTES=1`, whatever the environment says).
    static AUDITED_FORM: Cell<bool> = const { Cell::new(false) };
    /// Whether this thread lowers as if the guard were off: the audit looks at the program's own
    /// barriers, not at the counters the guard makes of them ([`audit_without_the_guard`]).
    static GUARD_OFF: Cell<bool> = const { Cell::new(false) };
    /// Whether the modules this thread finishes are audited (the kept skips' form is being tried).
    static WANT: Cell<bool> = const { Cell::new(false) };
    /// The audit of the last module this thread finished with barriers in it.
    static LAST: RefCell<Option<Audit>> = const { RefCell::new(None) };
}

/// `VICTORY_HANG_AUDIT=1`: one line on stderr for each module with a group barrier; `=2` the
/// module's control flow and instructions too.
fn printing() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_HANG_AUDIT").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether `VICTORY_HANG_AUDIT` asks for the lines of the corpus run.
pub(super) fn reporting() -> bool {
    printing() > 0
}

/// Whether the lines of `VICTORY_HANG_AUDIT` are asked for (`victory translate` then tells the
/// translator which program it is translating, so that the lines name it).
pub fn audit_asked_for() -> bool {
    printing() > 0
}

/// Forgets the last audit (a program starts).
pub(super) fn forget() {
    LAST.take();
}

/// Audits the modules this thread finishes from now on (and forgets the last audit), until
/// [`stop_auditing`].
pub(super) fn audit_from_now_on() {
    WANT.set(true);
    LAST.take();
}

/// Lowers as if the guard were off (or as it is) from now on: the audit of a form that has the
/// guard's counters in place of its barriers would be of the counters' waits.
pub(super) fn audit_without_the_guard(off: bool) {
    GUARD_OFF.set(off);
}

/// Lowers the programs this thread lowers from now on as the audited kept skips' form is made
/// (or stops doing so): [`AUDITED_FORM`].
pub(super) fn audited_form(on: bool) {
    AUDITED_FORM.set(on);
}

/// Whether the nested loops with a group barrier are bounded ([`NESTED_LOOP_LIMIT`]).
pub(super) fn nested_loops_bounded() -> bool {
    AUDITED_FORM.get()
}

/// Whether every loop cut at its limit leaves a note, whatever `VICTORY_LOOP_NOTES` says.
pub(super) fn cuts_noted() -> bool {
    AUDITED_FORM.get()
}

/// The bound of the waits of the two host waves of a console wave in the form being made (`None`:
/// the plain form's own, [`super::lower`]'s `PAIR_SPINS`).
pub(super) fn audited_pair_spins() -> Option<u32> {
    if !AUDITED_FORM.get() {
        return None;
    }
    #[cfg(test)]
    if let Some(spins) = TEST_PAIR_SPINS.get() {
        return Some(spins);
    }
    Some(pair_spins())
}

/// The bound of the audited form's pair waits: `VICTORY_KEPT_SKIPS_PAIR_SPINS`, else the default.
pub(super) fn pair_spins() -> u32 {
    parse_pair_spins(std::env::var("VICTORY_KEPT_SKIPS_PAIR_SPINS").ok().as_deref())
}

pub(super) fn stop_auditing() {
    WANT.set(false);
}

/// The audit of the last module finished since [`audit_from_now_on`], if it had barriers.
pub(super) fn last_audit() -> Option<Audit> {
    LAST.with_borrow(Clone::clone)
}

/// Called with every finished module: audits it where that was asked for.
pub(super) fn finished(m: &super::bitcode::Module, tag: u32) {
    #[cfg(test)]
    TEST_MODULE.set(Some(m.clone()));
    if !WANT.get() && printing() == 0 {
        return;
    }
    let audit = m.audit_barriers();
    // (the waits of the two host waves of a console wave are audited too: a module with only those
    // can still hang a half that waits for a half that went another way)
    if audit.barriers == 0 && audit.waits == 0 {
        LAST.take();
        return;
    }
    if printing() > 0 {
        eprintln!("HANG-AUDIT #{:07x} {}", tag & 0x0FFF_FFFF, audit.describe());
    }
    if printing() > 1 {
        eprintln!("{}", m.listing());
    }
    LAST.set(Some(audit));
}

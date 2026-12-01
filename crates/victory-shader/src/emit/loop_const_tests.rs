//! The constant-count rule (`VICTORY_LOOP_CONST`, `loop_bound.rs`) in the translation of a
//! program: a loop whose count the program fixes gets that count as its limit where it is over
//! the stage's, within the cap; a loop whose bound is data keeps the stage's; a limit the table
//! names wins; and the translation says when the rule had something to do. Lowered on the host
//! (no card needed).

use std::collections::HashSet;

use super::wave64_tests::{lowered, native_of};
use super::{HostShader, LoopLimits, loop_bound, lower};
use crate::ir;

/// A loop that counts in s6 and goes round until `compare` (a compare of s6 that sets SCC when
/// it is through), then stores the count to dword 0 of the raw UAV.
fn program(compare: u32) -> [u32; 8] {
    [
        0xBE86_0380, // s_mov_b32 s6, 0
        0x8006_8106, // L: s_add_u32 s6, s6, 1
        compare,
        0xBF85_0001, // s_cbranch_scc1 past the jump
        0xBF82_FFFC, // s_branch L
        0x7E00_0206, // v_mov_b32 v0, s6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]
}

/// `s_cmpk_ge_u32 s6, n`: the loop is through after `n` rounds.
fn through_after(n: u32) -> [u32; 8] {
    program(0xB606_0000 | n)
}

/// The program lowered with `VICTORY_LOOP_LIMITS=spec` and the rule as `rule` says
/// (`VICTORY_LOOP_CONST`, its cap), and whether the translation noted a raised loop.
fn shader(code: &[u32], spec: &str, rule: (bool, u32)) -> (HostShader, bool) {
    let native = native_of(code, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    lower::set_program_tag(b"a program");
    lower::TEST_LOOP_LIMITS.with_borrow_mut(|t| *t = Some(LoopLimits::parse(spec)));
    lower::TEST_LOOP_CONST.set(Some(rule));
    loop_bound::reset_raised();
    let result = lowered(&native, &p, &HashSet::new());
    let raised = loop_bound::take_raised();
    lower::TEST_LOOP_CONST.set(None);
    lower::TEST_LOOP_LIMITS.with_borrow_mut(|t| *t = None);
    (result.expect("lower"), raised)
}

#[test]
fn a_constant_loop_over_the_stage_limit_gets_its_count_and_the_translation_says_so() {
    let code = through_after(6000);
    // (a compute loop's own limit is 4096)
    let on = shader(&code, "", (true, 8192));
    let off = shader(&code, "", (false, 8192));
    assert!(on.1 && off.1, "noted whether the rule is on or not");
    assert_ne!(on.0.dxil, off.0.dxil);
    assert_eq!(
        on.0.dxil,
        shader(&code, "cs=6001", (false, 0)).0.dxil,
        "the count and one more"
    );
    // (a table that names the loop's stage makes the same translation without the rule)
    assert_eq!(off.0.dxil, shader(&code, "cs=4096", (false, 0)).0.dxil);
}

#[test]
fn the_cap_keeps_a_longer_loop_at_the_stage_limit() {
    let code = through_after(6000);
    let capped = shader(&code, "", (true, 5000));
    let off = shader(&code, "", (false, 5000));
    assert!(capped.1, "it is still a loop the rule is about");
    assert_eq!(capped.0.dxil, off.0.dxil);
    // (the cap itself is in: 6000 rounds with a cap of 6000)
    let at_the_cap = shader(&code, "", (true, 6000));
    assert_eq!(
        at_the_cap.0.dxil,
        shader(&code, "cs=6001", (false, 0)).0.dxil
    );
}

#[test]
fn a_loop_whose_bound_is_data_keeps_the_stage_limit() {
    // s_cmp_ge_u32 s6, s8 (s8 comes from the load of the program's first words)
    let code = program(0xBF09_0806);
    let on = shader(&code, "", (true, 65536));
    let off = shader(&code, "", (false, 65536));
    assert!(!on.1 && !off.1, "nothing to raise");
    assert_eq!(on.0.dxil, off.0.dxil);
}

#[test]
fn a_constant_loop_within_the_stage_limit_is_not_touched() {
    let code = through_after(100);
    let on = shader(&code, "", (true, 65536));
    let off = shader(&code, "", (false, 65536));
    assert!(!on.1 && !off.1);
    assert_eq!(on.0.dxil, off.0.dxil);
}

#[test]
fn a_limit_the_table_names_wins_over_the_rule() {
    let code = through_after(6000);
    let on = shader(&code, "cs=5000", (true, 8192));
    let off = shader(&code, "cs=5000", (false, 8192));
    assert_eq!(on.0.dxil, off.0.dxil);
    let by_program = format!("{}=5000", &blake3::hash(b"a program").to_hex()[..5]);
    assert_eq!(shader(&code, &by_program, (true, 8192)).0.dxil, on.0.dxil);
}

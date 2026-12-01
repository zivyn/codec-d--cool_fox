//! The proof of a loop's constant count (`loop_bound.rs`) on synthetic programs: the shapes the
//! console compiler makes (a counter set to a constant, stepped one at a time or by an unrolled
//! copy's steps, compared with a constant) get their count, and every loop whose bound is
//! data, or whose counter is not provably one, gets none. No card needed.

use super::loop_bound::{MAX_TRIPS, limit_with_rule, trips};
use crate::ir;

const END: u32 = 0xBF81_0000;

/// No loop has a count.
const NONE: [u32; 0] = [];

/// `s_mov_b32 s<s>, <k>` (an inline constant, 0 to 64).
const fn mov(s: u32, k: u32) -> u32 {
    0xBE80_0300 | s << 16 | (128 + k)
}

/// `s_add_i32 s<d>, s<a>, <k>` (an inline constant).
const fn add(d: u32, a: u32, k: u32) -> u32 {
    0x8000_0000 | 2 << 23 | d << 16 | (128 + k) << 8 | a
}

/// `s_sub_u32 s<d>, s<a>, <k>`.
const fn sub(d: u32, a: u32, k: u32) -> u32 {
    0x8000_0000 | 1 << 23 | d << 16 | (128 + k) << 8 | a
}

/// `s_add_i32 s<d>, s<a>, s<b>`.
const fn add_reg(d: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | 2 << 23 | d << 16 | b << 8 | a
}

/// `s_movk_i32 s<s>, imm`.
const fn movk(s: u32, imm: u32) -> u32 {
    0xB000_0000 | s << 16 | imm
}

/// A SOPK compare (`op`: 3 eq_i32, 9 eq_u32, 0xc ge_u32, 0xd lt_u32...) of `s<s>` with `imm`.
const fn cmpk(op: u32, s: u32, imm: u32) -> u32 {
    0xB000_0000 | op << 23 | s << 16 | imm
}

/// A SOPC compare (`op`: 0 eq_i32, 6 eq_u32, 7 lg_u32, 0xa lt_u32...) of `s<a>` with `s<b>`.
const fn cmp(op: u32, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op << 16 | b << 8 | a
}

/// `s_cmp_* s<a>, <k>` against an inline constant.
const fn cmp_k(op: u32, a: u32, k: u32) -> u32 {
    0xBF00_0000 | op << 16 | (128 + k) << 8 | a
}

const fn scc0(simm: i16) -> u32 {
    0xBF84_0000 | simm as u16 as u32
}

const fn scc1(simm: i16) -> u32 {
    0xBF85_0000 | simm as u16 as u32
}

const fn jump(simm: i16) -> u32 {
    0xBF82_0000 | simm as u16 as u32
}

/// The proven counts of the program, in the order of the loops' blocks.
fn counts(code: &[u32]) -> Vec<u32> {
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&bytes, false, 4).expect("ir::build");
    let mut found: Vec<(usize, u32)> = trips(&p).into_iter().collect();
    found.sort_unstable();
    found.into_iter().map(|f| f.1).collect()
}

#[test]
fn a_plain_counter_loop_has_its_count() {
    // s2 = 0; do { s2 += 1 } while (s2 != 512)
    assert_eq!(
        counts(&[mov(2, 0), add(2, 2, 1), cmpk(3, 2, 0x200), scc0(-3), END]),
        [512]
    );
    // (the same with the branch the other way round)
    assert_eq!(
        counts(&[mov(2, 0), add(2, 2, 1), cmpk(4, 2, 0x200), scc1(-3), END]),
        [512]
    );
    // do { s2 += 1 } while (s2 < 10)
    assert_eq!(
        counts(&[mov(2, 0), add(2, 2, 1), cmpk(0xd, 2, 10), scc1(-3), END]),
        [10]
    );
}

#[test]
fn an_unrolled_loop_counts_its_rounds_not_its_steps() {
    // four steps a round, the bound 0x400: 256 rounds
    let code = [
        mov(2, 0),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        cmpk(3, 2, 0x400),
        scc0(-6),
        END,
    ];
    assert_eq!(counts(&code), [256]);
    // the same through two registers, as the compiler writes it
    let code = [
        mov(1, 0),
        add(0, 1, 1),
        add(0, 0, 1),
        add(0, 0, 1),
        add(1, 0, 1),
        cmpk(3, 1, 0x400),
        scc0(-6),
        END,
    ];
    assert_eq!(counts(&code), [256]);
    // two such loops one after the other
    let code = [
        mov(2, 0),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        cmpk(3, 2, 0x400),
        scc0(-6),
        mov(5, 0),
        add(5, 5, 1),
        add(5, 5, 1),
        cmpk(3, 5, 0x40),
        scc0(-4),
        END,
    ];
    assert_eq!(counts(&code), [256, 32]);
}

#[test]
fn a_decrementing_counter_has_its_count() {
    // s2 = 300; do { s2 -= 1 } while (s2 != 0)
    assert_eq!(
        counts(&[movk(2, 300), sub(2, 2, 1), cmp_k(7, 2, 0), scc1(-3), END]),
        [300]
    );
    // a step of three: 300 is a multiple of it
    assert_eq!(
        counts(&[movk(2, 300), sub(2, 2, 3), cmp_k(7, 2, 0), scc1(-3), END]),
        [100]
    );
}

#[test]
fn a_test_at_the_top_counts_the_header_runs() {
    // for (s2 = 0; s2 < 5; s2++): the header runs six times (the sixth leaves)
    let code = [
        mov(2, 0),
        cmpk(0xc, 2, 5),
        scc1(2),
        add(2, 2, 1),
        jump(-4),
        END,
    ];
    assert_eq!(counts(&code), [6]);
}

#[test]
fn a_loop_whose_bound_is_data_has_no_count() {
    // the bound is an input register
    assert_eq!(
        counts(&[mov(2, 0), add(2, 2, 1), cmp(0xa, 2, 5), scc1(-3), END]),
        NONE
    );
    // the step is
    assert_eq!(
        counts(&[
            mov(2, 0),
            add_reg(2, 2, 5),
            cmpk(3, 2, 0x200),
            scc0(-3),
            END
        ]),
        NONE
    );
    // the start is
    assert_eq!(
        counts(&[add(2, 5, 0), add(2, 2, 1), cmpk(3, 2, 0x200), scc0(-3), END]),
        NONE
    );
    // a counter that is stepped on one path only
    let code = [
        mov(2, 0),
        cmp_k(6, 5, 0),
        scc1(1),
        add(2, 2, 1),
        cmpk(3, 2, 0x100),
        scc0(-5),
        END,
    ];
    assert_eq!(counts(&code), NONE);
    // a loop with no compare of its counter at all
    assert_eq!(
        counts(&[mov(2, 0), add(2, 2, 1), cmp_k(7, 5, 0), scc1(-3), END]),
        NONE
    );
}

#[test]
fn a_counter_that_never_meets_its_bound_has_no_count() {
    // steps of four never make 0x402
    let code = [
        mov(2, 0),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        add(2, 2, 1),
        cmpk(3, 2, 0x402),
        scc0(-6),
        END,
    ];
    assert_eq!(counts(&code), NONE);
    // a bound further than the proof looks (a literal: s_cmp_eq_u32 s2, 100000)
    let code = [mov(2, 0), add(2, 2, 1), 0xBF06_FF02, 100_000, scc0(-4), END];
    assert!(100_000 > MAX_TRIPS);
    assert_eq!(counts(&code), NONE);
    // and the most it looks for is in
    let code = [mov(2, 0), add(2, 2, 1), cmpk(9, 2, 0xFFFF), scc0(-3), END];
    assert_eq!(counts(&code), [65_535]);
}

#[test]
fn the_limit_is_the_count_plus_one_within_the_cap() {
    // (base, count, rule on, cap) -> (limit, raised)
    assert_eq!(limit_with_rule(128, Some(256), true, 4096), (257, true));
    assert_eq!(
        limit_with_rule(128, Some(256), false, 4096),
        (128, true),
        "off: the stage's, but noted"
    );
    assert_eq!(
        limit_with_rule(128, Some(4096), true, 4096),
        (4097, true),
        "the cap itself is in"
    );
    assert_eq!(
        limit_with_rule(128, Some(4097), true, 4096),
        (128, true),
        "past the cap"
    );
    assert_eq!(
        limit_with_rule(128, Some(100), true, 4096),
        (128, false),
        "a short loop is not touched"
    );
    assert_eq!(
        limit_with_rule(128, Some(128), true, 4096),
        (128, false),
        "the stage's limit allows it"
    );
    assert_eq!(
        limit_with_rule(128, None, true, 4096),
        (128, false),
        "no proof, no change"
    );
    assert_eq!(limit_with_rule(4096, Some(6000), true, 8192), (6001, true));
}

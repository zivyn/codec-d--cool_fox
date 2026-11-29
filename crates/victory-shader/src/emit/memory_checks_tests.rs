//! `VICTORY_STORE_READS_UAV` and `VICTORY_IDXEN_CHECK` (`lower::memory_checks`): synthetic compute
//! programs, lowered with each switch off and on, validated by `dxil.dll` when present, and run on
//! the hardware GPU and WARP where the answer shows in the data.
//!
//! - The `glc` accesses are coherent only with the first switch, and nothing else changes with it:
//!   a store through a table's UAV, and a load and a store of title memory by address. Whether a
//!   handle is coherent does not show in the data on a GPU that does not need it, so these look at
//!   the code written: another program with the switch on, the same with it off, and the same
//!   program with no `glc` access either way.
//! - An indexed access through a root view checks the index against the record count with the
//!   second switch: a store at an index that wrapped to -1 and one at the record count store
//!   nothing, a load there reads 0, an atomic does nothing and returns 0; with the switch off the
//!   one at the record count lands in the dword it names.

use super::HostShader;
use super::host::{Dispatch, Host, Root, View};
use super::intersect_tests::build_compute_shader;
use super::lower::memory_checks::{TEST_IDXEN, TEST_STORE_READS};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

const S_ENDPGM: u32 = 0xBF81_0000;

fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

fn native(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    threads: u32,
) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers `program` with the switches as named (`None`: as the environment has them).
fn build(program: &NativeProgram, store_reads: Option<bool>, idxen: Option<bool>) -> HostShader {
    let was = (
        TEST_STORE_READS.replace(store_reads),
        TEST_IDXEN.replace(idxen),
    );
    let built = build_compute_shader(program);
    TEST_STORE_READS.set(was.0);
    TEST_IDXEN.set(was.1);
    built.expect("lower and validate").0
}

/// A store of one dword through the table's UAV (the first entry), `glc` or not.
fn table_store(glc: bool) -> NativeProgram {
    let words = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0300,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[0:1], 0x0
        0x7E02_0287, // v_mov_b32 v1, 7
        0x7E00_0280, // v_mov_b32 v0, 0
        // buffer_store_dword v1, v0, s[12:15], 0 offen (glc)
        0xE070_1000 | if glc { 0x4000 } else { 0 },
        0x8003_0100,
        S_ENDPGM,
    ];
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    native(&words, vec![param(RootType::Table, 0, 1, 0)], used, 1)
}

/// A load and a store of title memory at the address (thread id, 3), `glc` or not.
fn memory_access(glc: bool) -> NativeProgram {
    let glc = if glc { 1 << 16 } else { 0 };
    let words = [
        0x7E02_0283, // v_mov_b32 v1, 3
        0xDC30_8000 | glc,
        0x037D_0000, // global_load_dword v3, v[0:1], off (glc)
        0xBF8C_0000, // s_waitcnt 0
        0xDC70_8000 | glc,
        0x007D_0300, // global_store_dword v[0:1], v3, off (glc)
        S_ENDPGM,
    ];
    native(&words, Vec::new(), Vec::new(), 1)
}

#[test]
fn glc_accesses_are_coherent_only_with_the_switch() {
    for (what, program) in [
        (
            "a store through a table's UAV",
            table_store as fn(bool) -> NativeProgram,
        ),
        ("an access to title memory by address", memory_access),
    ] {
        let (plain, glc) = (program(false), program(true));
        let off = build(&glc, Some(false), None);
        assert_eq!(
            off.dxil,
            build(&glc, Some(false), None).dxil,
            "{what}: the same each time"
        );
        let on = build(&glc, Some(true), None);
        assert_ne!(
            on.dxil, off.dxil,
            "{what}: glc is coherent with the switch on"
        );
        assert_eq!(
            build(&plain, Some(true), None).dxil,
            build(&plain, Some(false), None).dxil,
            "{what}: no glc, nothing changes"
        );
        // And the idxen switch alone changes neither (no indexed access through a root view).
        assert_eq!(
            build(&glc, Some(false), Some(true)).dxil,
            off.dxil,
            "{what}"
        );
    }
}

/// The root view the indexed accesses go through.
const SLOT: u8 = 5;
/// Records the descriptor says it has, and dwords the buffer has.
const RECORDS: u32 = 8;
const DWORDS: usize = 16;
const FILL: u32 = 0xAAAA_AAAA;

/// Four threads, each at index `4 * tid - 1` of a root UAV of four-byte records (-1, 3, 7, 11 for
/// a descriptor of 8): the thread stores `tid + 64` there, loads it back, adds 1 to it with an
/// atomic that returns the old value, and writes the loaded and returned dwords to the table's
/// UAV at `tid * 8`.
fn indexed() -> NativeProgram {
    let words = [
        0xBE8C_0300, // s_mov_b32 s12, s0
        0xBE8D_0380, // s_mov_b32 s13, 0
        0xF408_0506,
        0xFA00_0000, // s_load_dwordx4 s[20:23], s[12:13], 0x0
        0xBE88_0301, // s_mov_b32 s8, s1
        0x8809_FF02,
        0x0010_0000, // s_or_b32 s9, s2, 0x100000
        0xBE8A_0388, // s_mov_b32 s10, 8
        0xBE8B_03FF,
        0x1101_4FAC, // s_mov_b32 s11, 0x11014fac (out-of-bounds select 1)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A02_02C1, // v_add_nc_u32 v1, -1, v1
        0x4A04_00C0, // v_add_nc_u32 v2, 64, v0
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x340C_0083, // v_lshlrev_b32 v6, 3, v0
        0xE070_2000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 idxen
        0xBF8C_0000, // s_waitcnt 0
        0xE030_2000,
        0x8002_0301, // buffer_load_dword v3, v1, s[8:11], 0 idxen
        0xE0C8_6000,
        0x8002_0501, // buffer_atomic_add v5, v1, s[8:11], 0 idxen glc
        0xBF8C_0000, // s_waitcnt 0
        0xE070_1000,
        0x8005_0306, // buffer_store_dword v3, v6, s[20:23], 0 offen
        0xE070_1004,
        0x8005_0506, // buffer_store_dword v5, v6, s[20:23], 0 offen offset:4
        S_ENDPGM,
    ];
    let used = |kind, root, table_offset_dwords, stride, user_data, slot| UsedResource {
        kind,
        root,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords: 4,
        user_data,
        slot,
    };
    native(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Descriptor, 1, 2, SLOT),
        ],
        vec![
            used(ResourceType::Uav, RootType::Table, 0, 0, 0, 0),
            used(ResourceType::Uav, RootType::Descriptor, 0, 4, 1, SLOT),
        ],
        4,
    )
}

#[test]
fn the_check_is_in_the_program_only_with_the_switch_and_only_for_an_indexed_access() {
    let program = indexed();
    let off = build(&program, None, Some(false));
    assert_eq!(
        off.dxil,
        build(&program, None, Some(false)).dxil,
        "the same each time"
    );
    let on = build(&program, None, Some(true));
    assert_ne!(on.dxil, off.dxil, "the index is checked with the switch on");
    // The other switch is no part of it, and a program with no indexed access is not touched.
    assert_eq!(build(&program, Some(true), Some(false)).dxil, off.dxil);
    let plain = table_store(false);
    assert_eq!(
        build(&plain, None, Some(true)).dxil,
        build(&plain, None, Some(false)).dxil
    );
}

/// Run on the hardware and WARP: the dwords each thread loaded and got back from the atomic, and
/// what the root UAV holds afterwards.
#[test]
fn an_index_not_below_the_records_loads_zero_stores_nothing_and_returns_zero() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let program = indexed();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                // (The runner of the CI has WARP: there the test must not pass by skipping.)
                assert!(
                    !(warp && std::env::var_os("CI").is_some()),
                    "no SM 6.6 WARP device on the CI"
                );
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        for checked in [true, false] {
            let shader = build(&program, None, Some(checked));
            let (root, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| {
                panic!("{label}, checked {checked}: compute_pipeline failed: {e}")
            });
            let user = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user)),
                            (1, Root::UavRead(DWORDS as u32, FILL)),
                        ],
                        views: &[View::RawUav(8)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}, checked {checked}: dispatch failed: {e}"));
            let (seen, buffer) = (&out[0], &out[1]);
            // Threads 1 and 2, at indices 3 and 7, are in range either way: they read back what they
            // stored, and the atomic returns it and adds 1.
            assert_eq!(
                seen[2..6],
                [65, 65, 66, 66],
                "{label}, checked {checked}: threads in range"
            );
            assert_eq!(buffer[3], 66, "{label}, checked {checked}");
            assert_eq!(buffer[7], 67, "{label}, checked {checked}");
            if checked {
                assert_eq!(
                    seen[0..2],
                    [0, 0],
                    "{label}: the index -1 reads 0 and returns 0"
                );
                assert_eq!(
                    seen[6..8],
                    [0, 0],
                    "{label}: the index past the records reads 0 and returns 0"
                );
                assert_eq!(
                    buffer[RECORDS as usize + 3],
                    FILL,
                    "{label}: nothing is stored past the records"
                );
            } else {
                // The record past the end is a dword of the buffer: stored, read back, added to.
                assert_eq!(
                    seen[6..8],
                    [67, 67],
                    "{label}: unchecked, the access goes where the index says"
                );
                assert_eq!(buffer[RECORDS as usize + 3], 68, "{label}: unchecked");
            }
            for (at, &word) in buffer.iter().enumerate() {
                if ![3, 7, RECORDS as usize + 3].contains(&at) {
                    assert_eq!(
                        word, FILL,
                        "{label}, checked {checked}: dword {at} was not written"
                    );
                }
            }
        }
    }
}

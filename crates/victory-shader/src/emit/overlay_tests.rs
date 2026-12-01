//! End-to-end tests of the overlay tables (`VICTORY_TABLE_OVERLAY`, `lower::overlay`): a synthetic GFX10
//! program that reads the first dword of three SRV buffers of its table (entries 0, 1 and 3) and stores them in
//! the UAV at entry 2, lowered with the switch off (every entry at the table's own slot) and on (an entry whose bit
//! is in the mask the host puts in the user data is at the delta slot plus the set bits below it), validated by
//! `dxil.dll` when present, and run on the hardware GPU and WARP: the overlay reads what a plain table holding
//! the entries it resolves to reads.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower::overlay::{ENTRIES, TEST_OVERLAY};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// The program: the table of views at s0 (SRVs at entries 0, 1 and 3, the UAV at entry 2); it loads the
/// dword at byte 0 of each SRV and stores the three at the UAV's first three dwords.
const PROGRAM: &[u32] = &[
    0xBE8C_0300, // s_mov_b32 s12, s0
    0xBE8D_0380, // s_mov_b32 s13, 0
    0xF408_0506, // s_load_dwordx4 s[20:23], s[12:13], 64
    0xFA00_0040,
    0xF408_0606, // s_load_dwordx4 s[24:27], s[12:13], 0
    0xFA00_0000,
    0xF408_0706, // s_load_dwordx4 s[28:31], s[12:13], 32
    0xFA00_0020,
    0xF408_0806, // s_load_dwordx4 s[32:35], s[12:13], 96
    0xFA00_0060,
    0xE030_0000, // buffer_load_dword v4, off, s[24:27], 0
    0x8006_0400,
    0xE030_0000, // buffer_load_dword v5, off, s[28:31], 0
    0x8007_0500,
    0xE030_0000, // buffer_load_dword v6, off, s[32:35], 0
    0x8008_0600,
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
    0x8005_0500,
    0xE070_0008, // buffer_store_dword v6, off, s[20:23], 0 offset:8
    0x8005_0600,
    0xBF81_0000, // s_endpgm
];

/// The entries the program reads.
const READ: [u32; 3] = [0, 1, 3];

/// Lowers [`PROGRAM`] (wave32, one thread) with the switch `on` or off.
fn build(on: bool) -> HostShader {
    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0, 1, 0)],
        used: vec![
            used(ResourceType::Srv, 0),
            used(ResourceType::Srv, 8),
            used(ResourceType::Uav, 16),
            used(ResourceType::Srv, 24),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io");
    TEST_OVERLAY.set(Some(on));
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    });
    TEST_OVERLAY.set(None);
    let lowered = lowered.expect("lowers");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        bindless: lowered.bindless,
        sparse: lowered.sparse,
        loop_const_raised: lowered.loop_const_raised,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

/// The slot entry `k` is read at: the delta slot plus the set bits below it when its bit is set, else its own
/// (`table + k`). The rule the translation implements ([`super::lower::overlay`]), for the tests to check it by.
fn slot_of(k: u32, table: u32, delta: u32, mask: u32) -> u32 {
    if mask >> k & 1 != 0 {
        delta + (mask & ((1u32 << k) - 1)).count_ones()
    } else {
        table + k
    }
}

/// The program names the overlay words for its table, off it names none.
#[test]
fn the_overlay_words_are_in_the_user_data_when_the_switch_is_on() {
    let off = build(false);
    assert!(
        off.user_data.iter().all(|u| u.root == RootType::Table),
        "{:?}",
        off.user_data
    );
    let on = build(true);
    for kind in [super::USER_TABLE_OVERLAY, super::USER_TABLE_OVERLAY + 1] {
        let words: Vec<_> = on
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(kind))
            .collect();
        assert_eq!(words.len(), 1, "{:?}", on.user_data);
        assert_eq!(words[0].slot, 0);
    }
    assert_ne!(on.dxil, off.dxil);
}

/// The reading rule, as the host will use it.
#[test]
fn the_slot_rule_places_the_delta_entries_in_order() {
    // Entries 1 and 3 are in the delta table, which begins at slot 40.
    let mask = 0b1010;
    let slots: Vec<u32> = (0..5).map(|k| slot_of(k, 8, 40, mask)).collect();
    assert_eq!(slots, [8, 40, 10, 41, 12]);
    // Entry 31 is the last the mask names.
    assert_eq!(slot_of(31, 0, 100, 1 << 31), 100);
    assert_eq!(slot_of(31, 0, 100, u32::MAX), 100 + 31);
    assert_eq!(ENTRIES, 32);
}

/// Runs the translation made with the switch `on` over the heap `views` with the table at slot 0, the overlay
/// words `delta` and `mask` (ignored when off), and returns the three dwords it stored.
fn run(on: bool, views: &[View], delta: u32, mask: u32, warp: bool) -> Option<Vec<u32>> {
    let host = Host::new(warp).ok()?;
    let shader = build(on);
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
    let mut user = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        user[u.index as usize] = match u.root {
            RootType::Other(k) if k == super::USER_TABLE_OVERLAY => delta,
            RootType::Other(_) => mask,
            _ => 0,
        };
    }
    let words = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(user))],
                views,
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(words[0][..3].to_vec())
}

/// The overlay reads what a plain table holding the entries it resolves to reads, for masks that put each of the
/// SRV entries, none, and several of them in the delta table.
#[test]
fn an_overlay_reads_what_the_plain_table_of_its_entries_reads() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // The heap: the base table (slots 0 to 3), the delta table from slot 4 on (three buffers).
    let data: Vec<[u32; 4]> = (0..7u32)
        .map(|i| [0x1000 + i, 0xdead, 0xbeef, 0xf00d])
        .collect();
    let view = |slot: usize| View::Buffer {
        data: &data[slot],
        stride: Stride::Raw,
    };
    let masks = [
        0b0000u32, 0b0001, 0b0010, 0b1000, 0b0011, 0b1001, 0b1010, 0b1011,
    ];
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        for &mask in &masks {
            let delta = 4;
            let overlay = [
                view(0),
                view(1),
                View::RawUav(8),
                view(3),
                view(4),
                view(5),
                view(6),
            ];
            // What the mask resolves each read to, as a plain table.
            let plain: Vec<View> = (0..4u32)
                .map(|k| {
                    if k == 2 {
                        View::RawUav(8)
                    } else {
                        view(slot_of(k, 0, delta, mask) as usize)
                    }
                })
                .collect();
            let expected: Vec<u32> = READ
                .iter()
                .map(|&k| 0x1000 + slot_of(k, 0, delta, mask))
                .collect();
            let Some(on) = run(true, &overlay, delta, mask, warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                break;
            };
            assert_eq!(on, expected, "{label}, mask {mask:#b}: the overlay's reads");
            let off = run(false, &plain, 0, 0, warp).expect("the device that ran the overlay");
            assert_eq!(
                on, off,
                "{label}, mask {mask:#b}: the overlay and the plain table"
            );
            ran += 1;
        }
    }
    eprintln!("overlay equivalence ran {ran} cases");
    // (The CI's runners have WARP: a run that compared nothing there is a test that proves nothing.)
    assert!(
        ran > 0 || std::env::var_os("GITHUB_ACTIONS").is_none(),
        "no device ran the overlay"
    );
}

/// With mask 0 an overlay program reads exactly what it reads without the switch from the same heap.
#[test]
fn mask_zero_is_the_plain_table() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let data: Vec<[u32; 4]> = (0..4u32).map(|i| [0x2000 + i, 1, 2, 3]).collect();
    let view = |slot: usize| View::Buffer {
        data: &data[slot],
        stride: Stride::Raw,
    };
    let views = [view(0), view(1), View::RawUav(8), view(3)];
    for warp in [false, true] {
        let (Some(on), Some(off)) = (
            run(true, &views, 99, 0, warp),
            run(false, &views, 0, 0, warp),
        ) else {
            continue;
        };
        assert_eq!(on, off);
        assert_eq!(on, [0x2000, 0x2001, 0x2003]);
    }
}

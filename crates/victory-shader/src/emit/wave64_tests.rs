//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
pub(super) fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
pub(super) fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        bindless: Vec::new(),
        sparse: Vec::new(),
        loop_const_raised: lowered.loop_const_raised,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("SKIPPED (no wave32 hardware): no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        bindless: Vec::new(),
        sparse: Vec::new(),
        loop_const_raised: false,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("SKIPPED (no wave32 hardware): the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
pub(super) fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// The same stack register, and what the trace programs do with the entries that are numbers:
/// `s_and` it with a literal. The structure takes the result for a mask (its source is one on
/// one path), yet where the numbers it is made of all have values it is the number the hardware
/// computes (`FullAdaptive` of the shadow rays stopped at it). The mask path gives its ballot's
/// bits, the other 5, each `and`ed with 0xFF.
#[test]
fn a_number_made_of_a_joined_stack_entry_is_computed_where_its_sources_are_numbers() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x8715_FF14, // s_and_b32 s21, s20, lit(0xff)
        0x0000_00FF,
        0x7E00_0215, // v_mov_b32 v0, s21
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    // (as `emit` makes it for a program the first translation refused for a mask read as data)
    let shader = lower::with_mask_numbers(|| lowered(&native, &p, &HashSet::new())).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, 0xFFu32), (10, 0, 0xFF), (4, 0, 0xF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the number the stack entry's bits make");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// 64 threads in one console wave, `if (t < s0) { n += 1; lds[t] = t + 1; out[t] = lds[(t + 16) & 63]; }`
/// after every thread has set `lds[t]` to -1, and `out[64 + t] = n` after it. The console runs
/// the wave's lanes in step, so the read inside the branch sees the writes of both host
/// waves' lanes. The count the branch changes and the join reads keeps the branch: it is
/// not one that only skips code no lane is left for.
pub(super) fn lds_read_after_write_in_a_lane_branch() -> NativeProgram {
    let words = [
        0xBE94_0380, // s_mov_b32 s20, 0
        0x7E08_02C1, // v_mov_b32 v4, -1
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xD834_0000, // ds_write_b32 v3, v4
        0x0000_0403,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 13, // s_cbranch_execz past the body
        0x8014_8114, // s_add_u32 s20, s20, 1
        0x4A08_0081, // v_add_nc_u32 v4, 1, v0
        0xD834_0000, // ds_write_b32 v3, v4
        0x0000_0403,
        0x4A0C_0090, // v_add_nc_u32 v6, 16, v0
        0x360C_0CBF, // v_and_b32 v6, 63, v6
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000, // ds_read_b32 v7, v6
        0x0700_0006,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000, // buffer_store_dword v7, v3, s[8:11], 0 offen
        0x8002_0703,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E10_0214, // v_mov_b32 v8, s20
        0xE070_1100, // buffer_store_dword v8, v3, s[8:11], 0 offen offset:256
        0x8002_0803,
    ];
    let mut native = native(&words);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// A console wave of 64 threads that reads in a lane branch what its own lanes wrote there,
/// whichever host wave they are in: nothing but taking the branch wave-wide
/// (`widen` in `emit`) lets the two host waves meet between the write and the read, so
/// that is the form `emit` ends with where no other form translates.
#[test]
fn a_lane_branch_that_writes_and_reads_lds_translates_wave_wide_as_a_last_resort() {
    let native = lds_read_after_write_in_a_lane_branch();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let container = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&container).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::emit(&c, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    let shader = shader.expect("a wave of 32 holds the console's wave through the wave-wide form");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 device (warp {warp}); not run");
            continue;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the device (warp {warp}) does not take this program; not run");
            continue;
        };
        // (an even count: the lane read from must have written)
        for below in [64u32, 48, 32, 20, 2] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = below;
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            for t in 0..64u32 {
                assert_eq!(out[0][64 + t as usize], 1, "warp {warp}, {below} threads in the branch, count at thread {t}");
                let from = (t + 16) & 63;
                let expected = match (t < below, from < below) {
                    (false, _) => 0,
                    (true, true) => from + 1,
                    (true, false) => u32::MAX,
                };
                assert_eq!(out[0][t as usize], expected, "warp {warp}, {below} threads in the branch, thread {t}");
            }
        }
    }
}

/// `lds_read_after_write_in_a_lane_branch` for `threads` threads, `threads / 64` console waves:
/// each wave reads inside the branch what its own lanes wrote (the lane 16 above, in the wave),
/// and `out[threads + t]` is what the wave's count `n` came to (1 if the wave entered the branch).
fn lds_in_a_lane_branch_per_console_wave(threads: u32, lds_units: u32) -> NativeProgram {
    let declared_bytes = (threads * 4).div_ceil(512).max(lds_units) * 512;
    let words = [
        0xBE94_0380, // s_mov_b32 s20, 0
        0xD760_0016, // v_readlane_b32 s22, v0, 3 (a lane read: the console wave's lanes are in step)
        0x0001_0700,
        0x7E08_02C1, // v_mov_b32 v4, -1
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xD834_0000, // ds_write_b32 v3, v4
        0x0000_0403,
        // a write past the program's shared memory, which the console drops
        0x4A14_06FF, // v_add_nc_u32 v10, lit, v3
        declared_bytes,
        0x7E16_02FF, // v_mov_b32 v11, lit
        0x0000_DEAD,
        0xD834_0000, // ds_write_b32 v10, v11
        0x0000_0B0A,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 16, // s_cbranch_execz past the body
        0x8014_8114, // s_add_u32 s20, s20, 1
        0x4A08_0081, // v_add_nc_u32 v4, 1, v0
        0xD834_0000, // ds_write_b32 v3, v4
        0x0000_0403,
        0x4A0C_0090, // v_add_nc_u32 v6, 16, v0
        0x360C_0CBF, // v_and_b32 v6, 63, v6
        0x2C12_0086, // v_lshrrev_b32 v9, 6, v0
        0x3412_1286, // v_lshlrev_b32 v9, 6, v9 (the first thread of the console wave)
        0x380C_1306, // v_or_b32 v6, v6, v9
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000, // ds_read_b32 v7, v6
        0x0700_0006,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000, // buffer_store_dword v7, v3, s[8:11], 0 offen
        0x8002_0703,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E10_0214, // v_mov_b32 v8, s20
        0xE070_1000 | (threads * 4), // buffer_store_dword v8, v3, s[8:11], 0 offen offset:threads*4
        0x8002_0803,
        // and a read past it, which gives 0
        0xD8D8_0000, // ds_read_b32 v12, v10
        0x0C00_000A,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000 | (threads * 8), // buffer_store_dword v12, v3, s[8:11], 0 offen offset:threads*8
        0x8002_0C03,
    ];
    let mut native = native_of(&words, true, threads);
    if let StageIo::Cs(cs) = &mut native.io {
        // 4 bytes of LDS per thread, in units of 512 (or `lds_units` of them, if more)
        cs.rsrc2 |= (threads * 4).div_ceil(512).max(lds_units) << 15;
    }
    native
}

/// Console waves of a group that take a branch around LDS accesses on their own. Wave 0 enters
/// it (and its two host waves meet there to see each other's writes) while wave 1 skips it and
/// goes on to the end, and the other way round: a group barrier inside the branch would wait
/// for threads of the wave that is not there. Each console wave's halves meet by counters of
/// their own ([`lower`]'s `pair_wait`) instead.
#[test]
fn console_waves_of_a_group_take_a_lane_branch_with_lds_on_their_own() {
    console_waves_branching(&[128, 192, 256], 0, 32768);
}

/// The same for programs that use all the 32 KiB: the exchange of the halves lies above them,
/// where an NVIDIA card runs shared memory that D3D12 does not promise (48 KiB per group).
#[test]
fn console_waves_of_a_group_that_fills_the_shared_memory_still_meet() {
    console_waves_branching(&[256, 384], 64, 49152);
}

fn console_waves_branching(sizes: &[u32], lds_units: u32, host_lds: u32) {
    for &threads in sizes {
        let native = lds_in_a_lane_branch_per_console_wave(threads, lds_units);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let container = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&container).unwrap();
        // (the waits that give up leave a note: the program asks for the list of faults)
        lower::set_program_tag(&threads.to_le_bytes());
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let lds = lower::TEST_HOST_LDS.replace(Some(host_lds));
        let shader = super::emit(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE.set(was);
        lower::TEST_HOST_LDS.set(lds);
        let shader = shader.unwrap_or_else(|e| panic!("{threads} threads: {e}"));
        if host_lds <= 32768
            && let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        // (WARP refuses waves of 32: the card only)
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 device; not run");
            continue;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the device does not take this program (waves of 32?); not run");
            continue;
        };
        // (the lanes below s0 take the branch: only the first console wave, only the second,
        // both, or one lane of the last)
        // (each case a few times over: the halves' order of arrival varies from run to run)
        for below in [threads, 64, 48, 20, 2, 0, threads - 8, threads - 1].into_iter().cycle().take(8 * 20) {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = below;
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(3 * threads)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            for t in 0..threads {
                let wave = t / 64;
                let entered = (wave * 64..(wave * 64 + 64).min(threads)).any(|u| u < below);
                assert_eq!(out[0][(threads + t) as usize], u32::from(entered), "{threads} threads, {below} below, wave of thread {t}");
                let from = (wave * 64) + ((t % 64 + 16) & 63);
                let expected = match (t < below, from < below) {
                    (false, _) => 0,
                    (true, true) => from + 1,
                    (true, false) => u32::MAX,
                };
                assert_eq!(out[0][t as usize], expected, "{threads} threads, {below} below, thread {t}");
                assert_eq!(out[0][(2 * threads + t) as usize], 0, "{threads} threads, {below} below, the read past the memory, thread {t}");
            }
        }
    }
    eprintln!("ran on the hardware device: console waves branching on their own");
}

/// A loop of `s1` rounds, each of which runs a lane branch with an LDS write and read and a lane
/// read of a lane of the console wave (so the two host waves meet in it) in `threads` threads
/// (one group): what a meeting of the host waves costs. Thread t gives out[t] = the sum over the
/// rounds of lane 40 of its console wave's `lane + round`.
fn meeting_loop(threads: u32) -> NativeProgram {
    let words = [
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE97_0380, // s_mov_b32 s23, 0
        0xBE98_0380, // s_mov_b32 s24, 0
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A08_0081, // v_add_nc_u32 v4, 1, v0
        // loop:
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_000A, // s_cbranch_execz skip
        0xD834_0000, // ds_write_b32 v3, v4
        0x0000_0403,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000, // ds_read_b32 v7, v3
        0x0700_0003,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A0A_0014, // v_add_nc_u32 v5, s20, v0
        0xD760_0016, // v_readlane_b32 s22, v5, 40
        0x0001_5105,
        0x8017_1617, // s_add_u32 s23, s23, s22
        0xBEFE_040C, // skip: s_mov_b64 exec, s[12:13]
        0x8014_8114, // s_add_u32 s20, s20, 1
        0xBF0A_0114, // s_cmp_lt_u32 s20, s1
        0xBF85_FFEF, // s_cbranch_scc1 loop
        0x8018_8118, // s_add_u32 s24, s24, 1
        0xBF0A_0218, // s_cmp_lt_u32 s24, s2
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBF85_FFEB, // s_cbranch_scc1 loop
        0x7E10_0217, // v_mov_b32 v8, s23
        0xE070_1000, // buffer_store_dword v8, v3, s[8:11], 0 offen
        0x8002_0803,
    ];
    let mut native = native_of(&words, true, threads);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= (threads * 4).div_ceil(512) << 15;
    }
    native
}

/// What a meeting of the host waves costs, by the time of a loop of them on the card (printed,
/// not asserted): a group of one console wave (group barriers) against a group of two (counters).
#[test]
fn a_meeting_of_the_host_waves_costs_this_much() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for threads in [64u32, 128] {
        let native = meeting_loop(threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let container = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&container).unwrap();
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let lds = lower::TEST_HOST_LDS.replace(Some(49152));
        let shader = super::emit(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE.set(was);
        lower::TEST_HOST_LDS.set(lds);
        let shader = shader.unwrap_or_else(|e| panic!("{threads} threads: {e}"));
        let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
        // (the results first, once; then the time of back-to-back dispatches)
        let user = |rounds: u32| {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=2) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = [threads, rounds, 1][d as usize];
                }
            }
            ud
        };
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(user(4000)))],
                    views: &[View::RawUav(threads)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        for t in 0..threads {
            let expected = 4000 * (t / 64 * 64 + 40) + 4000 * 3999 / 2;
            assert_eq!(out[0][t as usize], expected, "{threads} threads, thread {t}");
        }
        let bench = [super::host::BenchView { index: 0, dwords: threads, uav: true, sysmem: false }];
        let time = |rounds: u32| {
            host.time_compute(&(root.clone(), pso.clone()), &user(rounds), &[], &bench, [1, 1, 1], 20)
                .expect("time_compute")
                .0
        };
        let (none, many) = (time(1), time(4000));
        eprintln!(
            "{threads} threads: {:.1} us a round of an LDS write, an LDS read and a lane read ({none:.2} ms for none, {many:.2} ms for 4000)",
            (many - none) * 1e3 / 4000.0
        );
    }
}

/// 64 threads in one console wave walk a chain through a buffer: thread t first stores the offset
/// of its successor, `(t + 5) & 63` dwords on, at its own dword; after a barrier every thread
/// follows the chain from offset 0 for `s1` steps (a load at the scalar offset, then
/// `v_readfirstlane` of what it found, the step the title's heap walks make), and gives the offset
/// it ends at in out[64 + t]. The `v_readlane` makes the console wave need both its host waves.
fn chain_walk() -> NativeProgram {
    let words = [
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A08_0085, // v_add_nc_u32 v4, 5, v0
        0x3608_08BF, // v_and_b32 v4, 63, v4
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xE070_1000, // buffer_store_dword v4, v3, s[8:11], 0 offen
        0x8002_0403,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBBFD_0000, // s_waitcnt_vscnt null, 0
        0xBF8A_0000, // s_barrier
        0xBE93_0380, // s_mov_b32 s19, 0
        0xBE95_0380, // s_mov_b32 s21, 0
        // loop:
        0xE030_0000, // buffer_load_dword v6, v0, s[8:11], s19
        0x1302_0600,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E26_0506, // v_readfirstlane_b32 s19, v6
        0x8015_8115, // s_add_u32 s21, s21, 1
        0xBF0A_0115, // s_cmp_lt_u32 s21, s1
        0xBF85_FFF9, // s_cbranch_scc1 loop
        0x7E0E_0213, // v_mov_b32 v7, s19
        0xE070_1100, // buffer_store_dword v7, v3, s[8:11], 0 offen offset:256
        0x8002_0703,
        0xD760_0016, // v_readlane_b32 s22, v0, 63
        0x0001_7F00,
    ];
    native(&words)
}

/// The walk is the same with the loads' values taken for alike in every lane (`VICTORY_UNIFORM_LOADS`
/// 2) as without, and the first-lane reads of them make no exchange of the two host waves: less code.
#[test]
fn a_walk_down_a_chain_gives_the_same_ends_when_its_loads_are_taken_for_alike() {
    let native = chain_walk();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let build = |level: u32| {
        let was = lower::TEST_UNIFORM_LOADS.replace(Some(level));
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        lower::TEST_UNIFORM_LOADS.set(was);
        shader.expect("lower")
    };
    let (plain, alike) = (build(0), build(2));
    assert!(alike.dxil.len() < plain.dxil.len(), "{} and {} bytes", alike.dxil.len(), plain.dxil.len());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        for shader in [&plain, &alike] {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for shader in [&plain, &alike] {
        let Ok((root, pso)) = host.compute_pipeline(shader) else { return };
        for steps in [1u32, 2, 7, 64, 100] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, 1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = steps;
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            for t in 0..64usize {
                assert_eq!(out[0][64 + t], (5 * steps & 63) * 4, "{steps} steps, thread {t}");
            }
        }
    }
    eprintln!("ran on the hardware device: the ends of the walk, as taken and as taken for alike");
}

/// The same walk by the lanes above `s0` only (a lane branch around it, so the loads and their
/// first-lane reads are under a guard: the console's first lane may be in either host wave, or
/// only in the upper one). Lane t above `s0` gives the offset the walk ends at in out[64 + t];
/// the others give 0.
fn chain_walk_above() -> NativeProgram {
    let words = [
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A08_0085, // v_add_nc_u32 v4, 5, v0
        0x3608_08BF, // v_and_b32 v4, 63, v4
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xE070_1000, // buffer_store_dword v4, v3, s[8:11], 0 offen
        0x8002_0403,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBBFD_0000, // s_waitcnt_vscnt null, 0
        0xBF8A_0000, // s_barrier
        0xBE93_0380, // s_mov_b32 s19, 0
        0xBE95_0380, // s_mov_b32 s21, 0
        0x7D82_0000, // v_cmp_lt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_000A, // s_cbranch_execz past the walk
        // loop:
        0xE030_0000, // buffer_load_dword v6, v0, s[8:11], s19
        0x1302_0600,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E26_0506, // v_readfirstlane_b32 s19, v6
        0x8015_8115, // s_add_u32 s21, s21, 1
        0xBF0A_0115, // s_cmp_lt_u32 s21, s1
        0xBF85_FFF9, // s_cbranch_scc1 loop
        0x7E0E_0213, // v_mov_b32 v7, s19
        0xE070_1100, // buffer_store_dword v7, v3, s[8:11], 0 offen offset:256
        0x8002_0703,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD760_0016, // v_readlane_b32 s22, v0, 63
        0x0001_7F00,
    ];
    native(&words)
}

/// With the load's value taken as the one every lane read (`VICTORY_UNIFORM_LOADS=3`) the walk of
/// the lanes above `s0` ends where it does without, whichever host wave has lanes there.
#[test]
fn a_walk_by_some_lanes_gives_the_same_ends_when_the_first_lane_reads_the_loads_own_value() {
    let native = chain_walk_above();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let container = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&container).unwrap();
    let build = |level: u32| {
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let (was, was_level) = (lower::TEST_HOST_WAVE.replace(Some(32)), lower::TEST_UNIFORM_LOADS.replace(Some(level)));
        let shader = super::emit(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE.set(was);
        lower::TEST_UNIFORM_LOADS.set(was_level);
        shader.unwrap_or_else(|e| panic!("level {level}: {e}"))
    };
    let (plain, shadowed) = (build(0), build(3));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        for shader in [&plain, &shadowed] {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for shader in [&plain, &shadowed] {
        let Ok((root, pso)) = host.compute_pipeline(shader) else { return };
        for (above, steps) in [(10u32, 7u32), (31, 7), (40, 7), (62, 3), (63, 3), (10, 64)] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = if d == 0 { above } else { steps };
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            for t in 0..64u32 {
                let expected = if t > above { (5 * steps & 63) * 4 } else { 0 };
                assert_eq!(out[0][64 + t as usize], expected, "above {above}, {steps} steps, lane {t}");
            }
        }
    }
    eprintln!("ran on the hardware device: the ends of the walks by some lanes");
}

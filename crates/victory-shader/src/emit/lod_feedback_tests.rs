//! `VICTORY_LOD_FEEDBACK=1`: a sample notes the level of detail it asks for in the root UAV `SLOT_LOD_FEEDBACK`,
//! at the heap slot of its texture, in eighths of a level and as an atomic minimum, in the frames the host opens a
//! window for (`USER_LOD_WINDOW`), and notes nothing in the others; with the switch off the program is what it was.

use super::host::{Dispatch, Host, Root, View};
use super::intersect_tests::build_compute_shader;
use super::lower::lod_feedback::TEST_LOD_FEEDBACK;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use windows::Win32::Graphics::Direct3D12::*;

const SIZE: usize = 64;
const MIPS: u16 = 7;

/// A compute program that samples a cube at the levels `lods` (`image_sample_l`) and stores what it reads.
fn program(lods: &[f32]) -> NativeProgram {
    let mut words = vec![
        0xBE81_0380,
        0xBE83_0380, // s1, s3 = 0 (upper halves of the tables)
        0xF40C_0400,
        0xFA00_0000, // cube SRV to s[16:23] from s[0:1]
        0xF408_0300,
        0xFA00_0020, // raw output UAV to s[12:15] from s[0:1]+32
        0xF408_0601,
        0xFA00_0000, // sampler to s[24:27] from s[2:3]
        0x7E1E_0280, // v15 = 0 for output byte offsets
    ];
    for (i, &lod) in lods.iter().enumerate() {
        for (reg, value) in [1.5f32, 1.5, 0.0, lod].iter().enumerate() {
            words.extend([0x7E00_02FF | ((reg as u32) << 17), value.to_bits()]);
        }
        // MIMG, CUBE, dmask:R, v0..v3 inputs, SRV s16, sampler s24, result v10 (image_sample_l).
        words.extend([0xF000_0118 | (0x24 << 18), 0x00C4_0A00]);
        // buffer_store_dword v10, v15, s[12:15], 0 offen offset:i*4
        words.extend([0xE070_1000 | (i as u32 * 4), 0x8003_0A0F]);
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |slot, user_data| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, at, words, slot, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 0,
        dwords: words,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table(0, 0), table(1, 2)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0, 0),
            range(ResourceType::Uav, 8, 4, 0, 0),
            range(ResourceType::Sampler, 0, 4, 1, 2),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [1, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    }
}

fn build(on: bool, lods: &[f32]) -> super::HostShader {
    let was = TEST_LOD_FEEDBACK.replace(Some(on));
    let built = build_compute_shader(&program(lods));
    TEST_LOD_FEEDBACK.set(was);
    built.expect("lower and validate").0
}

#[test]
fn the_program_is_what_it_was_with_the_switch_off_and_asks_for_the_buffer_and_the_window_with_it_on() {
    let lods = [3.5, 2.0, 5.0];
    let off = build(false, &lods);
    assert!(!off.root_uavs.contains(&super::SLOT_LOD_FEEDBACK));
    assert!(off.user_data.iter().all(|u| u.root != RootType::Other(super::USER_LOD_WINDOW)));
    assert_eq!(off.dxil, build(false, &lods).dxil, "the same each time");
    let on = build(true, &lods);
    assert!(on.root_uavs.contains(&super::SLOT_LOD_FEEDBACK), "{:?}", on.root_uavs);
    assert_eq!(on.user_data.iter().filter(|u| u.root == RootType::Other(super::USER_LOD_WINDOW)).count(), 1);
    assert!(on.dxil.len() > off.dxil.len());
}

/// Run on WARP and the hardware: the least level of the samples, in eighths, is at the slot of the cube's view
/// (slot 0 of the heap) when the window is open, and nothing is written when it is not.
#[test]
fn the_least_level_sampled_is_noted_at_the_slot_of_the_texture_in_the_frames_of_the_window() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lods = [3.5f32, 2.0, 5.0];
    let shader = build(true, &lods);
    let window = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_LOD_WINDOW))
        .expect("the window word")
        .index as usize;
    let texels: Vec<_> = (0..6)
        .flat_map(|_| {
            (0..MIPS).flat_map(|mip| std::iter::repeat_n([f32::from(mip); 4], (SIZE >> mip).pow(2)))
        })
        .collect();
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        MaxAnisotropy: 1,
        ..Default::default()
    };
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            // (The runner of the CI has WARP: there the test must not pass by skipping.)
            assert!(!(warp && std::env::var_os("CI").is_some()), "no SM 6.6 WARP device on the CI");
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).unwrap();
        for open in [0u32, 1] {
            let mut user = vec![0u32; shader.user_data_dwords().max(1) as usize];
            user[window] = open;
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(user)), (1, Root::UavRead(4096, u32::MAX))],
                        views: &[View::Cube(SIZE as u32, MIPS, &texels), View::RawUav(lods.len() as u32)],
                        samplers: &[sampler],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            // The samples themselves are the same with the window open or shut: the level is the red channel.
            let seen: Vec<f32> = out[0].iter().copied().map(f32::from_bits).collect();
            for (got, want) in seen.iter().zip(lods) {
                assert!((got - want).abs() < 0.02, "{name} window {open}: {seen:?}");
            }
            let notes = &out[1];
            if open == 1 {
                assert_eq!(notes[0], 16, "{name}: 2.0 levels are 16 eighths, the least of the three");
            } else {
                assert_eq!(notes[0], u32::MAX, "{name}: nothing noted with the window shut");
            }
            assert!(notes[1..].iter().all(|&n| n == u32::MAX), "{name}: no other slot is touched");
        }
    }
}

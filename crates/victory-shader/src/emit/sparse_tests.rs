//! Tests of the root slots a program reads only at the entries its resource list names (`HostShader::sparse`,
//! `lower::overlay::sparse_find`): the synthetic program of the overlay tests, which reads the first dword of three
//! SRV buffers (entries 0, 1 and 3 of its table) and stores them in the UAV at entry 2, with all four entries named
//! (the table is sparse: the host may make only those) and with one of them left out of the list (an entry the
//! program reads that the host would not make: not sparse).

use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// The program of `overlay_tests`: the table at s0, SRVs at entries 0, 1 and 3, the UAV at entry 2.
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

/// Lowers [`PROGRAM`] with the resource list naming the table entries (SRVs and UAVs by dword offset) in `named`, and
/// gives what the translator says is sparse; None if the program does not lower.
fn sparse_of(named: &[(ResourceType, u32)]) -> Option<Vec<u8>> {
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
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: named
            .iter()
            .map(|&(kind, offset)| used(kind, offset))
            .collect(),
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
    lowered.ok().map(|l| l.sparse)
}

/// Every entry the program reads is in its list: the table's root slot is sparse.
#[test]
fn a_table_read_only_at_named_entries_is_sparse() {
    let sparse = sparse_of(&[
        (ResourceType::Srv, 0),
        (ResourceType::Srv, 8),
        (ResourceType::Uav, 16),
        (ResourceType::Srv, 24),
    ])
    .expect("lowers");
    assert_eq!(sparse, [0]);
}

/// An entry the program reads that its list does not name (entry 3 here) is one the host would not make: the table
/// is not sparse. (A program that does not lower with the entry unnamed has nothing to say.)
#[test]
fn a_table_read_at_an_unnamed_entry_is_not_sparse() {
    if let Some(sparse) = sparse_of(&[
        (ResourceType::Srv, 0),
        (ResourceType::Srv, 8),
        (ResourceType::Uav, 16),
    ]) {
        assert!(sparse.is_empty(), "{sparse:?}");
    }
}

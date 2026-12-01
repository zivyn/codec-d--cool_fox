//! The ray-tracing node test end to end: a synthetic compute program that
//! runs `image_bvh64_intersect_ray` (or the 32-bit form) once per thread,
//! lowered to DXIL, validated by `dxil.dll` when present, run on the host
//! GPU and WARP, and compared dword for dword with the CPU reference
//! ([`crate::bvh`]).
//!
//! The nodes are in a raw buffer. Two ways to name it are run: the
//! buffer's descriptor from the program's table (a resource of the host,
//! [`crate::resource::BvhNodes::Resource`]), and the title's way, a
//! descriptor of numbers over title memory with the structure's address in
//! the node pointer or in the descriptor. These tests have no host that
//! keeps copies of title memory and their directory, so for the second
//! they put a stand-in under the node reader
//! (`lower::intersect::TEST_MEMORY`); without it the same program reads
//! through the directory, which is only checked to lower and validate.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower::intersect::{TEST_FAULT_READS, TEST_INVERTED, TEST_MEMORY, TEST_MISS, TEST_PROBE};
use super::{HostShader, lower, validator};
use crate::bvh::{self, Ray, tests as nodes};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::resource::BvhNodes;
use crate::{ShaderError, io, ir, resource, structure};

/// Threads of one group, each with its own record.
const THREADS: u32 = 32;
/// Bytes of a thread's record: the node pointer (two dwords), the ray's
/// extent, origin, direction and inverse direction, and whether the
/// thread runs the instruction.
const RECORD: u32 = 64;
/// Where the nodes start in the buffer.
const NODES: u32 = THREADS * RECORD;
/// What the result registers hold before the instruction.
const BEFORE: [u32; 4] = [1, 2, 3, 4];

/// How the program names the nodes' memory.
#[derive(Clone, Copy, PartialEq)]
enum Descriptor {
    /// The buffer's descriptor from the table.
    Table,
    /// Numbers, as the title builds it: dwords 0 and 1 (the base address
    /// in 256-byte units and the box sorting bit); the size and the rest of
    /// the flags as the title sets them.
    Numbers(u32, u32),
}

/// The descriptor the title builds for the 64-bit form: the whole address
/// space, sorted boxes, barycentrics returned.
const WHOLE: Descriptor = Descriptor::Numbers(0, bvh::BOX_SORT);

/// The program: per thread, the record's twelve operand dwords in v1-v12,
/// the instruction's result in v13-v16 (under a lane mask of the threads
/// whose record says so), stored to the UAV at 16 bytes a thread.
fn program(wide: bool, descriptor: Descriptor) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        // v_mov_b32 v13+k, 1+k
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k));
    }
    let rsrc = match descriptor {
        Descriptor::Table => 8,
        Descriptor::Numbers(word0, word1) => {
            // s_mov_b32 s24, word0
            w.extend([0xBE98_03FF, word0]);
            if word1 == bvh::BOX_SORT {
                // As the title makes it.
                w.push(0xBE99_0B81); // s_brev_b32 s25, 1
            } else {
                w.extend([0xBE99_03FF, word1]); // s_mov_b32 s25, word1
            }
            w.extend([
                0xBE9A_03C1, // s_mov_b32 s26, -1
                0xBE9B_03FF,
                0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            ]);
            24
        }
    };
    w.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    let first = 0x0000_0D01 | (rsrc >> 2) << 16;
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF198_9F07, first, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn native(words: &[u32]) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 22,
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
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers the program; the DXIL is validated when the validator is there.
fn build(
    wide: bool,
    descriptor: Descriptor,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    build_compute_shader(&native(&program(wide, descriptor)))
}

/// `native`, a compute program, translated (the tests' own way: no container).
pub(super) fn build_compute_shader(
    native: &NativeProgram,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    })?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        bindless: Vec::new(),
        sparse: Vec::new(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok((shader, res))
}

/// One thread's test: a node (by its index in the node list), the kind its
/// pointer carries, and the ray; `None` leaves the thread masked out.
type Case = Option<(usize, u32, Ray)>;

/// The scene: node dwords (a 32-bit box node takes 32, the others 16) and
/// where each node starts, in dwords from the first node.
struct Scene {
    words: Vec<u32>,
    starts: Vec<usize>,
}

impl Scene {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            starts: Vec::new(),
        }
    }

    /// Adds a node of `dwords` (16 or 32) and returns its index.
    fn add(&mut self, node: [u32; 28], dwords: usize) -> usize {
        self.starts.push(self.words.len());
        let mut padded = [0u32; 32];
        padded[..28].copy_from_slice(&node);
        // Bytes the instruction must not read as part of the node: what
        // follows a 64-byte node, and a box node's last 16 bytes.
        for w in padded.iter_mut().skip(if dwords == 16 { 16 } else { 28 }) {
            *w = 0x7fc0_dead;
        }
        self.words.extend(&padded[..dwords]);
        self.starts.len() - 1
    }

    /// The pointer of node `n` with `kind`, counted from the first node.
    fn pointer(&self, n: usize, kind: u32) -> u32 {
        (4 * self.starts[n] as u32) >> 3 | kind
    }

    /// What the instruction reads of node `n`.
    fn node(&self, n: usize) -> [u32; 28] {
        std::array::from_fn(|k| self.words.get(self.starts[n] + k).copied().unwrap_or(0))
    }
}

/// A small generator of repeatable numbers.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// A float in -1..1 in steps of 1/4096 (exactly representable).
    fn unit(&mut self) -> f32 {
        (self.next() % 8193) as f32 / 4096.0 - 1.0
    }

    fn vector(&mut self, scale: f32) -> [f32; 3] {
        [
            self.unit() * scale,
            self.unit() * scale,
            self.unit() * scale,
        ]
    }
}

/// The scene and batches of cases over it.
fn scene() -> (Scene, Vec<Vec<Case>>) {
    let mut s = Scene::new();
    let mut g = Numbers(0x5eed);
    const UNIT: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let moved =
        |b: [f32; 6], by: [f32; 3]| -> [f32; 6] { std::array::from_fn(|k| b[k] + by[k % 3]) };
    let off = [f32::NAN; 6];
    let mut box_nodes = Vec::new();
    // The boxes of the reference's own tests, in both widths.
    let lined = [
        moved(UNIT, [30.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 5.0, 0.0]),
        moved(UNIT, [20.0, 0.0, 0.0]),
    ];
    let ids = [0x105, 0x20c, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids, lined), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids, lined), 16), 4));
    // Boxes around the origin, one switched off, one child missing.
    let around = [
        UNIT,
        moved(UNIT, [0.5, 0.5, 0.5]),
        off,
        [-4.0, -0.25, -0.25, 4.0, 0.25, 0.25],
    ];
    let ids2 = [8, bvh::NONE, 24, 0x1fff_fffc];
    box_nodes.push((s.add(nodes::box32(ids2, around), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids2, around), 16), 4));
    // A child that is not there with inverted infinite bounds (the title's
    // builder leaves such slots): every ray "enters" it at minus infinity.
    let mut empty = lined;
    empty[1] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let ids3 = [0x105, bvh::NONE, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids3, empty), 32), 5));
    // Boxes inverted on an axis (`VICTORY_BVH_INVERTED_MISS` misses them): finite on one axis
    // and on two, infinite on all (the 16-bit form has no infinities in the tests' rounding), and
    // a flat box and ones a ray enters beside them.
    let (up, down) = (f32::INFINITY, f32::NEG_INFINITY);
    let slot = [up, up, up, down, down, down];
    let flat = [40.0, -1.0, -1.0, 40.0, 1.0, 1.0];
    let inverted_xy = [21.0, 1.0, -1.0, 19.0, -1.0, 1.0];
    let inverted_y = [-1.0, 3.0, -1.0, 1.0, 1.0, 1.0];
    let ids4 = [0x105, 0x20c, 0x304, 0x400];
    let mirrored32 = [moved(UNIT, [30.0, 0.0, 0.0]), inverted_xy, slot, flat];
    let mirrored16 = [moved(UNIT, [30.0, 0.0, 0.0]), inverted_xy, inverted_y, flat];
    let mirrored = [
        (s.add(nodes::box32(ids4, mirrored32), 32), 5),
        (s.add(nodes::box16(ids4, mirrored16), 16), 4),
    ];
    // Random boxes.
    for n in 0..6 {
        let boxes: [[f32; 6]; 4] = std::array::from_fn(|_| {
            let (c, h) = (g.vector(8.0), g.vector(2.0).map(f32::abs));
            std::array::from_fn(|k| c[k % 3] + if k < 3 { -h[k] } else { h[k - 3] })
        });
        let ids: [u32; 4] = std::array::from_fn(|k| 0x1000 * (n + 1) + 8 * k as u32 + 5);
        if n % 2 == 0 {
            box_nodes.push((s.add(nodes::box32(ids, boxes), 32), 5));
        } else {
            box_nodes.push((s.add(nodes::box16(ids, boxes), 16), 4));
        }
    }
    // Triangles: one of the reference's tests, a pair as the title's
    // builder stores it, all four triangles of a full node with turned
    // ids, random ones.
    let mut triangle_nodes = Vec::new();
    let front = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];
    triangle_nodes.push((s.add(nodes::triangles(&front, 9), 16), 0));
    let pair = s.add(
        nodes::triangles(
            &[front[0], front[1], front[2], [2.0, 2.0, 5.0]],
            9 | 0x80 | 6 << 8,
        ),
        16,
    );
    triangle_nodes.extend([(pair, 0), (pair, 1)]);
    let five = [
        [-3.0, -1.0, 6.0],
        [-1.0, 2.0, 6.5],
        [1.0, -1.0, 6.0],
        [3.0, 2.0, 6.5],
        [5.0, -1.0, 7.0],
    ];
    // I and J per triangle: (1, 2), (2, 0), (0, 1), (1, 2).
    let full = s.add(nodes::triangles(&five, 9 | 2 << 8 | 4 << 16 | 9 << 24), 16);
    triangle_nodes.extend((0..4).map(|k| (full, k)));
    for _ in 0..5 {
        let c = g.vector(6.0);
        let v: [[f32; 3]; 3] = std::array::from_fn(|_| {
            let d = g.vector(3.0);
            [c[0] + d[0], c[1] + d[1], c[2] + d[2]]
        });
        triangle_nodes.push((s.add(nodes::triangles(&v, 9), 16), 0));
    }
    let mut cases: Vec<Case> = Vec::new();
    // Rays of the reference's tests against the lined-up boxes.
    for &(n, kind) in &box_nodes[..2] {
        for (origin, direction, extent) in [
            ([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.5),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.0),
            ([0.0; 3], [-1.0, 0.0, 0.0], 1000.0),
            ([40.0, 0.0, 0.0], [-2.0, 0.0, 0.0], 1000.0),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 0.5, 0.25], [1.0, -0.0, 0.0], 1000.0),
            ([0.0; 3], [0.0; 3], 1000.0),
        ] {
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Rays at the inverted boxes: along x from the origin (the inverted box lies on the way, its
    // mirror between 19 and 21), shortened to stop before the box beyond, back from the far side,
    // and up the y axis through the inverted box at x = 20.
    for &(n, kind) in &mirrored {
        for (origin, direction, extent) in [
            ([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
            ([0.0; 3], [1.0, 0.0, 0.0], 25.0),
            ([45.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 1000.0),
            ([20.0, -5.0, 0.0], [0.0, 1.0, 0.0], 100.0),
            ([0.0, 2.0, 0.0], [1.0, -0.125, 0.0], 100.0),
        ] {
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Random rays at every box node, half of them aimed at a box.
    for &(n, kind) in &box_nodes {
        let words = s.node(n);
        let boxes = if kind == 5 {
            bvh::boxes32(&words)
        } else {
            bvh::boxes16(&words)
        };
        for k in 0..12 {
            let origin = g.vector(12.0);
            let direction = if k % 2 == 0 {
                let b = boxes[(k / 2) % 4];
                if b[0].is_nan() {
                    g.vector(1.0)
                } else {
                    std::array::from_fn(|a| (b[a] + b[3 + a]) / 2.0 - origin[a] + g.unit() / 2.0)
                }
            } else {
                g.vector(1.0)
            };
            let extent = if k % 3 == 0 { 6.0 } else { 100.0 };
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Rays at every triangle: aimed inside, at an edge, at a vertex, past
    // it, from both sides, along each axis.
    for &(n, kind) in &triangle_nodes {
        let p = bvh::triangle_vertices(&s.node(n), kind);
        let at = |w: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a])
        };
        for (k, w) in [
            [0.5, 0.25, 0.25],
            [0.125, 0.75, 0.125],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [1.0, 0.0, 0.0],
            [0.75, 0.75, -0.5],
            [-0.25, 0.5, 0.75],
            [0.25, 0.25, 0.5],
        ]
        .into_iter()
        .enumerate()
        {
            let target = at(w);
            let origin = if k % 2 == 0 { [0.0; 3] } else { g.vector(16.0) };
            let mut direction: [f32; 3] = std::array::from_fn(|a| target[a] - origin[a]);
            if k == 7 {
                // The triangle lies behind.
                direction = direction.map(|d| -d);
            }
            cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
        }
        for axis in 0..3 {
            for sign in [1.0f32, -1.0] {
                let target = at([0.25, 0.5, 0.25]);
                let mut origin = target;
                origin[axis] -= 8.0 * sign;
                let mut direction = [0.0; 3];
                direction[axis] = sign;
                cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
            }
        }
    }
    // Kinds the instruction does not read, and threads masked out.
    let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
    cases.extend([
        Some((triangle_nodes[0].0, 6, ray)),
        Some((triangle_nodes[0].0, 7, ray)),
        None,
        Some((
            box_nodes[0].0,
            5,
            Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
        )),
        None,
    ]);
    let batches = cases
        .chunks(THREADS as usize)
        .map(<[Case]>::to_vec)
        .collect();
    (s, batches)
}

/// The buffer for one batch: the threads' records, then the nodes. Node
/// pointers count from `base` before the first node, in bytes.
fn buffer(scene: &Scene, batch: &[Case], base: u64) -> Vec<u32> {
    let mut data = vec![0u32; (NODES / 4) as usize];
    for (t, case) in batch.iter().enumerate() {
        let Some((n, kind, ray)) = case else { continue };
        let r = &mut data[t * (RECORD / 4) as usize..][..13];
        let pointer = (base >> 3) + u64::from(scene.pointer(*n, *kind));
        (r[0], r[1]) = (pointer as u32, (pointer >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
        r[12] = 1;
    }
    data.extend(&scene.words);
    data
}

fn expected(scene: &Scene, case: &Case, sort: bool, inverted_miss: bool) -> [u32; 4] {
    match case {
        Some((n, kind, ray)) => bvh::intersect_as(&scene.node(*n), *kind, ray, sort, inverted_miss),
        None => BEFORE,
    }
}

/// Sets the tests' title memory for this thread until dropped.
struct Memory;

impl Memory {
    fn at(base: u64) -> Self {
        // Heap slot 0: the buffer of records and nodes.
        TEST_MEMORY.set(Some((0, base)));
        Self
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        TEST_MEMORY.set(None);
    }
}

/// Runs every batch on the hardware adapter and WARP and compares with
/// the reference. `pointers` is what node pointers count from, in bytes
/// before the first node.
fn run(wide: bool, descriptor: Descriptor, pointers: u64, sort: bool) {
    run_as(wide, descriptor, pointers, sort, false);
}

/// [`run`] with the box test lowered as `VICTORY_BVH_INVERTED_MISS` says (`inverted_miss`), and
/// the reference as it says.
fn run_as(wide: bool, descriptor: Descriptor, pointers: u64, sort: bool, inverted_miss: bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_INVERTED.set(None);
        }
    }
    TEST_INVERTED.set(Some(inverted_miss));
    let _reset = Reset;
    let (shader, res) = build(wide, descriptor).expect("the program lowers");
    assert_eq!(res.bvh.len(), 1);
    let (scene, batches) = scene();
    // The reference must see a bit of everything, or the comparison
    // proves little.
    let all: Vec<&Case> = batches.iter().flatten().collect();
    let results: Vec<[u32; 4]> = all.iter().map(|c| expected(&scene, c, sort, inverted_miss)).collect();
    let boxes = |hits: usize| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 4 | 5, _)))
                    && r.iter().filter(|&&x| x != bvh::NONE).count() == hits
            })
            .count()
    };
    let triangles = |hit: bool| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 0..=3, _))) && (r[0] != f32::INFINITY.to_bits()) == hit
            })
            .count()
    };
    assert!(
        boxes(0) > 5 && boxes(1) > 5 && boxes(2) > 5 && boxes(3) > 0,
        "box cases"
    );
    assert!(
        triangles(true) > 30 && triangles(false) > 30,
        "triangle cases"
    );
    // Sorting must matter to some case, or the unsorted run proves nothing.
    assert!(
        all.iter()
            .any(|c| expected(&scene, c, true, inverted_miss) != expected(&scene, c, false, inverted_miss)),
        "no case tells sorted from unsorted"
    );
    // The inverted boxes must matter to some case, or the run with them missed proves nothing.
    assert!(
        all.iter().any(|c| expected(&scene, c, sort, true) != expected(&scene, c, sort, false)),
        "no case tells an inverted box missed from entered"
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (b, batch) in batches.iter().enumerate() {
            let data = buffer(&scene, batch, pointers);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5]))],
                        views: &[
                            View::Buffer {
                                data: &data,
                                stride: Stride::Raw,
                            },
                            View::RawUav(4 * THREADS),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                let case = batch.get(t).copied().flatten();
                let want = match batch.get(t) {
                    Some(c) => expected(&scene, c, sort, inverted_miss),
                    // A thread past the batch: its record is zeros, so it
                    // is masked out.
                    None => BEFORE,
                };
                let got = &out[0][4 * t..4 * t + 4];
                assert_eq!(
                    got,
                    want,
                    "{label}, batch {b} thread {t}: {case:x?}\n got {:x?} = {:?}\nwant {:x?} = {:?}",
                    got,
                    got.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(),
                    want,
                    want.map(f32::from_bits),
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

#[test]
fn the_64_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    // Pointers count from the buffer's start.
    run(true, Descriptor::Table, u64::from(NODES), true);
    assert_eq!(
        build(true, Descriptor::Table).unwrap().1.bvh[0].1,
        BvhNodes::Resource
    );
}

#[test]
fn the_32_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    run(false, Descriptor::Table, u64::from(NODES), true);
}

/// Where the tests' title memory puts the buffer: past 4 GiB, on 256 bytes.
const BASE: u64 = 0x12_3456_7800;

#[test]
fn the_64_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's way: one descriptor for all of memory, the structure's
    // address folded into a 64-bit pointer.
    let _memory = Memory::at(BASE);
    run(true, WHOLE, BASE + u64::from(NODES), true);
}

#[test]
fn the_32_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's other way: the structure's address in the descriptor
    // (in 256-byte units, 40 bits), a 32-bit pointer from there. Here with
    // an address past 2^40 bytes, and without box sorting.
    let base = 0x312_3456_7800u64;
    let structure = base + u64::from(NODES);
    let _memory = Memory::at(base);
    let descriptor = Descriptor::Numbers((structure >> 8) as u32, (structure >> 40) as u32);
    run(false, descriptor, 0, false);
    // And sorted.
    let descriptor = Descriptor::Numbers(
        (structure >> 8) as u32,
        (structure >> 40) as u32 | bvh::BOX_SORT,
    );
    run(false, descriptor, 0, true);
}

/// `VICTORY_BVH_INVERTED_MISS`: the emitted box test misses a box whose minimum is above its
/// maximum on an axis, as the reference does, dword for dword, in both widths and both ways of
/// naming the memory; without it the same boxes are entered as before.
#[test]
fn the_box_test_that_misses_inverted_boxes_matches_the_reference_on_the_card() {
    run_as(true, Descriptor::Table, u64::from(NODES), true, true);
    run_as(false, Descriptor::Table, u64::from(NODES), true, true);
    {
        let _memory = Memory::at(BASE);
        run_as(true, WHOLE, BASE + u64::from(NODES), true, true);
    }
    {
        // The 32-bit form with the structure's address in the descriptor, unsorted.
        let base = 0x312_3456_7800u64;
        let structure = base + u64::from(NODES);
        let _memory = Memory::at(base);
        let descriptor = Descriptor::Numbers((structure >> 8) as u32, (structure >> 40) as u32);
        run_as(false, descriptor, 0, false, true);
    }
    // And the box test as it was, over the same scene, with the inverted boxes entered.
    run_as(true, Descriptor::Table, u64::from(NODES), true, false);
}

/// The switch changes the code of a program that has the box test and only that.
#[test]
fn the_inverted_box_switch_is_in_the_code_only_when_on() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_INVERTED.set(None);
        }
    }
    let _reset = Reset;
    for wide in [true, false] {
        TEST_INVERTED.set(Some(false));
        let plain = build(wide, Descriptor::Table).expect("lowers").0;
        let again = build(wide, Descriptor::Table).expect("lowers again").0;
        assert_eq!(plain.dxil, again.dxil, "the same program lowers to the same bytes");
        TEST_INVERTED.set(Some(true));
        let missed = build(wide, Descriptor::Table).expect("lowers with inverted boxes missed").0;
        assert_ne!(missed.dxil, plain.dxil, "the compares are in the code");
    }
}

/// `VICTORY_BVH_FAULT_READS`: the pages a node test asks the host to fetch. One page for each
/// lane, none of them in the directory, so every page the shader looks at is missing: a triangle
/// node and a box node that run ask for theirs, an instance and a procedural primitive (answered
/// without a read) ask for none with the switch and for theirs without it, and a lane that does
/// not run asks for none either way. The results are the same in both.
#[test]
fn only_the_lanes_that_read_a_node_ask_for_its_page() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_FAULT_READS.set(None);
        }
    }
    let _reset = Reset;
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // (kind, runs): the page of each lane is its own.
    let first_page = 16u32;
    let cases = [(4, true), (0, true), (6, true), (7, true), (4, false)];
    let mut data = vec![0; (NODES / 4) as usize];
    for (lane, (kind, active)) in cases.into_iter().enumerate() {
        let page = first_page + lane as u32;
        let record = &mut data[lane * (RECORD / 4) as usize..];
        // (the node's address is (pointer >> 3) << 6: the pointer is the page's in 8-byte units)
        record[0] = (page << 13) | kind;
        record[2] = 100.0f32.to_bits();
        record[6] = 1.0f32.to_bits();
        record[9] = 1.0f32.to_bits();
        record[10] = f32::INFINITY.to_bits();
        record[11] = f32::INFINITY.to_bits();
        record[12] = u32::from(active);
    }
    // A directory of pages that have no copy.
    let directory = vec![0; 2 * (first_page as usize + cases.len())];
    let note = |page: u32| ((page % (super::MEMORY_FAULTS - 1) + 1) as usize, page);
    for (reads_only, pages) in [(true, vec![0, 1]), (false, vec![0, 1, 2, 3])] {
        let want_notes: Vec<(usize, u32)> = pages.iter().map(|&k| note(first_page + k)).collect();
        TEST_FAULT_READS.set(Some(reads_only));
        let (shader, _) = build(true, WHOLE).expect("lowers through the directory");
        let (narrow, _) = build(false, WHOLE).expect("lowers through the directory");
        for (label, warp) in [("hardware", false), ("WARP", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            for (wide, shader) in [(true, &shader), (false, &narrow)] {
                let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
                // (the view heap slot of the memory copies: the third view, which reads zeros)
                let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    if u.root == RootType::Other(super::USER_MEMORY_BASE) {
                        constants[u.index as usize] = 2;
                    }
                }
                // (root parameters: the user data, the faults buffer, the directory)
                let out = host
                    .dispatch(&root, &pso, &Dispatch {
                        roots: vec![
                            (0, Root::Constants(constants)),
                            (1, Root::UavRead(super::MEMORY_FAULTS, 0)),
                            (2, Root::View { srv: true, data: directory.clone() }),
                        ],
                        views: &[
                            View::Buffer { data: &data, stride: Stride::Raw },
                            View::RawUav(4 * THREADS),
                            View::Buffer { data: &[0; 32], stride: Stride::Raw },
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    })
                    .expect("dispatch with pages that have no copy");
                let results = [
                    [bvh::NONE; 4],
                    bvh::MISS.map(f32::to_bits),
                    bvh::MISS.map(f32::to_bits),
                    bvh::MISS.map(f32::to_bits),
                    BEFORE,
                ];
                for (lane, want) in results.iter().enumerate() {
                    assert_eq!(
                        &out[0][4 * lane..4 * lane + 4],
                        want,
                        "{label} wide={wide} reads_only={reads_only} lane={lane}"
                    );
                }
                let noted: Vec<(usize, u32)> = out[1]
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, page)| page != 0)
                    .collect();
                assert_eq!(noted, want_notes, "{label} wide={wide} reads_only={reads_only}: pages noted, by place");
            }
        }
    }
}

#[test]
fn a_descriptor_of_numbers_is_title_memory_read_through_the_directory() {
    for wide in [true, false] {
        let native = native(&program(wide, WHOLE));
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
        // The flags the title sets: sorted boxes, barycentrics, a
        // ray-tracing structure. No resource is taken for it: the buffer
        // loads' and the store's descriptors are all there is.
        assert_eq!(res.bvh.len(), 1);
        assert_eq!(
            res.bvh[0].1,
            BvhNodes::Memory {
                word1: 0x8000_0000,
                word3: 0x8900_03ff
            }
        );
        assert_eq!(res.descriptors.len(), 5);
        // Without the tests' stand-in the nodes are read as the title's
        // programs will read them: through the host's directory of title
        // memory. The program lowers and validates, and asks the host for
        // the directory and for the list of pages it found no copy of.
        let (shader, _) = build(wide, WHOLE).expect("lowers through the directory");
        assert!(shader.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(shader.root_uavs.contains(&super::SLOT_FAULTS));
    }
}

#[test]
fn a_structure_that_returns_triangle_ids_is_refused_by_name() {
    // Triangle return mode 0 (bit 24 of dword 3 clear): the last two
    // result dwords would be a triangle id and a hit status.
    let mut words = program(true, WHOLE);
    let flags = words.iter().position(|&w| w == 0x8900_03FF).unwrap();
    words[flags] = 0x8800_03FF;
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let io = io::raise(&p, &native).expect("io::raise");
    let r = lower::lower(&lower::Parts {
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
    match r {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a ray-tracing structure that returns triangle ids");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// The nodes of a structure that holds nothing, as the title's rays find it while its structure
/// builder is off: nodes of zeros (a page nobody wrote) as a box in each width and under each
/// of the four triangles, the builder's own empty slots (no child, inverted infinite bounds), and
/// the two kinds nothing reads. The rays begin away from the origin, where the zeros lie, so none
/// of them is through a node's degenerate box.
fn empty_scene() -> (Scene, Vec<Vec<Case>>) {
    let mut s = Scene::new();
    let mut g = Numbers(0xe9);
    let (up, down) = (f32::INFINITY, f32::NEG_INFINITY);
    let slot = [up, up, up, down, down, down];
    let mut at: Vec<(usize, u32)> = Vec::new();
    at.push((s.add(nodes::box32([0; 4], [[0.0; 6]; 4]), 32), 5));
    at.push((s.add(nodes::box16([0; 4], [[0.0; 6]; 4]), 16), 4));
    at.push((s.add(nodes::box32([bvh::NONE; 4], [slot; 4]), 32), 5));
    let zero = s.add(
        nodes::triangles(&[[0.0; 3]; 5], 9 | 2 << 8 | 4 << 16 | 9 << 24),
        16,
    );
    at.extend((0..4).map(|k| (zero, k)));
    at.extend([(zero, 6), (zero, 7)]);
    let mut cases: Vec<Case> = Vec::new();
    for &(n, kind) in &at {
        for _ in 0..10 {
            let o = g.vector(6.0);
            let origin = [o[0] + 20.0, o[1] + 23.0, o[2] + 27.0];
            cases.push(Some((n, kind, Ray::new(origin, g.vector(1.0), 100.0))));
        }
    }
    cases.insert(7, None);
    cases.push(None);
    let batches = cases
        .chunks(THREADS as usize)
        .map(<[Case]>::to_vec)
        .collect();
    (s, batches)
}

/// Runs [`empty_scene`] through the node test lowered with the short circuit (`miss`,
/// `VICTORY_BVH_MISS`) or without, on the hardware adapter and WARP: every box answers with no
/// child and everything else with the triangle miss, and so does the reference, which reads
/// the nodes: the short circuit changes nothing about an empty structure.
fn run_empty(miss: bool, wide: bool, descriptor: Descriptor, pointers: u64, sort: bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MISS.set(None);
        }
    }
    TEST_MISS.set(Some(miss));
    let _reset = Reset;
    let (shader, _) = build(wide, descriptor).expect("the program lowers");
    let (scene, batches) = empty_scene();
    let want_of = |case: &Case| -> [u32; 4] {
        match case {
            Some((_, kind, _)) if kind & 6 == 4 => [bvh::NONE; 4],
            Some(_) => bvh::MISS.map(f32::to_bits),
            None => BEFORE,
        }
    };
    let all: Vec<&Case> = batches.iter().flatten().collect();
    assert!(all.iter().filter(|c| c.is_some()).count() > 80, "cases");
    for &case in &all {
        assert_eq!(
            expected(&scene, case, sort, false),
            want_of(case),
            "the reference, {case:x?}"
        );
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (b, batch) in batches.iter().enumerate() {
            let data = buffer(&scene, batch, pointers);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5]))],
                        views: &[
                            View::Buffer {
                                data: &data,
                                stride: Stride::Raw,
                            },
                            View::RawUav(4 * THREADS),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                let want = batch.get(t).map_or(BEFORE, want_of);
                let got = &out[0][4 * t..4 * t + 4];
                assert_eq!(
                    got,
                    want,
                    "{label}, miss {miss}, batch {b} thread {t}: {:x?}",
                    batch.get(t)
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

#[test]
fn an_empty_structure_gives_the_same_answers_with_and_without_the_short_circuit() {
    for miss in [false, true] {
        // The node's buffer named by the table's descriptor, in both forms of the instruction.
        for wide in [true, false] {
            run_empty(miss, wide, Descriptor::Table, u64::from(NODES), true);
        }
        // Title memory, the 64-bit form with the address in the pointer.
        {
            let _memory = Memory::at(BASE);
            run_empty(miss, true, WHOLE, BASE + u64::from(NODES), true);
        }
        // And the 32-bit form with it in the descriptor, unsorted.
        {
            let base = 0x312_3456_7800u64;
            let structure = base + u64::from(NODES);
            let _memory = Memory::at(base);
            let descriptor = Descriptor::Numbers((structure >> 8) as u32, (structure >> 40) as u32);
            run_empty(miss, false, descriptor, 0, false);
        }
    }
}

#[test]
fn the_short_circuit_asks_for_no_title_memory() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MISS.set(None);
        }
    }
    let _reset = Reset;
    for wide in [true, false] {
        // As it reads nodes: the directory of pages, and the list of the pages it found empty.
        TEST_MISS.set(Some(false));
        let (shader, _) = build(wide, WHOLE).expect("lowers through the directory");
        assert!(shader.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(shader.root_uavs.contains(&super::SLOT_FAULTS));
        // With the short circuit it reads nothing and notes nothing.
        TEST_MISS.set(Some(true));
        let (shader, _) = build(wide, WHOLE).expect("lowers without it");
        assert!(!shader.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(!shader.root_uavs.contains(&super::SLOT_FAULTS));
    }
}

/// `VICTORY_BVH_PROBE`: a program that reads title memory by address lowers and validates with the
/// reference bit (a page that carries `MEMORY_PROBE` is read and noted), asks the host for the same
/// views as without, and its DXIL is another (the switch is in the shader cache's key by its name).
#[test]
fn the_reference_bit_in_a_directory_entry_lowers_and_changes_only_the_program_that_asks() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_PROBE.set(None);
        }
    }
    let _reset = Reset;
    for wide in [true, false] {
        TEST_PROBE.set(Some(false));
        let (plain, _) = build(wide, WHOLE).expect("lowers through the directory");
        let again = build(wide, WHOLE).expect("lowers again").0;
        assert_eq!(plain.dxil, again.dxil, "the same program lowers to the same bytes");
        TEST_PROBE.set(Some(true));
        let (probed, _) = build(wide, WHOLE).expect("lowers with the reference bit");
        assert!(probed.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(probed.root_uavs.contains(&super::SLOT_FAULTS));
        assert_eq!(probed.root_srvs, plain.root_srvs);
        assert_eq!(probed.root_uavs, plain.root_uavs);
        assert_ne!(probed.dxil, plain.dxil, "the flag is looked at");
        // The flag has a bit of its own, below the read-only one and above the copy numbers.
        assert_eq!(super::MEMORY_PROBE & super::MEMORY_READ_ONLY, 0);
        assert!(super::MEMORY_PROBE > 0xFFF);
    }
}

/// Whole walks over structures made by [`crate::bvh_build`]: the card (and
/// WARP) tests the nodes the walk asks for, a dispatch for every 32 rays'
/// next node, and the walk is the CPU's own state machine. Every ray must
/// end with the hit, and the number of node tests, the CPU walk has: the
/// emitted node test is right over a whole tree (child order, the extent
/// shortened by each hit, 16-bit and 32-bit boxes, triangles) and not only
/// per node.
#[test]
fn walks_over_a_built_structure_with_the_emitted_node_test_match_the_cpu_walk() {
    use crate::bvh_build::{self, Options, Walker};
    let mut g = Numbers(0xb7d);
    let triangles: Vec<bvh_build::Triangle> = (0..150)
        .map(|_| {
            let c = g.vector(10.0);
            std::array::from_fn(|_| {
                let o = g.vector(1.5);
                [c[0] + o[0], c[1] + o[1], c[2] + o[2]]
            })
        })
        .collect();
    let rays: Vec<Ray> = (0..96)
        .map(|_| {
            let o = g.vector(14.0);
            let target = g.vector(8.0);
            Ray::new(
                o,
                [target[0] - o[0], target[1] - o[1], target[2] - o[2]],
                1.0e9,
            )
        })
        .collect();
    // The title's way with a 32-bit pointer: the structure's address in
    // the descriptor, pointers from its start, boxes sorted.
    let base = 0x312_3456_7800u64;
    let structure = base + u64::from(NODES);
    let _memory = Memory::at(base);
    let descriptor = Descriptor::Numbers(
        (structure >> 8) as u32,
        (structure >> 40) as u32 | bvh::BOX_SORT,
    );
    let (shader, _) = build(false, descriptor).expect("the program lowers");
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for wide_boxes in [false, true] {
            let built = bvh_build::build(&triangles, Options { wide_boxes });
            let mut walkers: Vec<Walker> =
                rays.iter().map(|r| Walker::new(built.root, *r)).collect();
            let mut rounds = 0;
            loop {
                let asked: Vec<(usize, u32)> = walkers
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(n, w)| w.ask().map(|pointer| (n, pointer)))
                    .collect();
                if asked.is_empty() {
                    break;
                }
                rounds += 1;
                for chunk in asked.chunks(THREADS as usize) {
                    let mut data = vec![0u32; (NODES / 4) as usize];
                    for (t, &(n, pointer)) in chunk.iter().enumerate() {
                        let ray = walkers[n].ray();
                        let r = &mut data[t * (RECORD / 4) as usize..][..13];
                        (r[0], r[1]) = (pointer, 0);
                        r[2] = ray.extent.to_bits();
                        for a in 0..3 {
                            r[3 + a] = ray.origin[a].to_bits();
                            r[6 + a] = ray.direction[a].to_bits();
                            r[9 + a] = ray.inverse[a].to_bits();
                        }
                        r[12] = 1;
                    }
                    data.extend(&built.words);
                    let out = host
                        .dispatch(
                            &root,
                            &pso,
                            &Dispatch {
                                roots: vec![(0, Root::Constants(vec![0; 5]))],
                                views: &[
                                    View::Buffer {
                                        data: &data,
                                        stride: Stride::Raw,
                                    },
                                    View::RawUav(4 * THREADS),
                                ],
                                samplers: &[],
                                groups: [1, 1, 1],
                            },
                        )
                        .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                    for (t, &(n, _)) in chunk.iter().enumerate() {
                        let result: [u32; 4] = out[0][4 * t..4 * t + 4].try_into().unwrap();
                        walkers[n].give(result);
                    }
                }
            }
            let mut hits = 0;
            for (n, (walker, ray)) in walkers.iter().zip(&rays).enumerate() {
                let (best, tests) = bvh_build::walk(&built, *ray, true);
                assert_eq!(
                    (walker.best, walker.tests),
                    (best, tests),
                    "{label}, wide {wide_boxes}, ray {n}: {ray:?}"
                );
                hits += usize::from(best.is_some());
            }
            assert!(hits > 15, "{label}: the rays must hit something: {hits}");
            assert!(
                rounds > 10,
                "{label}: the walks are deeper than {rounds} rounds"
            );
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

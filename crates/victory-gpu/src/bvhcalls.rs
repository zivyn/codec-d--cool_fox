//! What the title asks of its ray-tracing structure builder, counted (`VICTORY_BVH_CALLS=1`, off by default).
//!
//! The title does not build ray-tracing structures itself: it calls the exports of `XboxBvhBuilder.dll` with the
//! descriptions of the D3D12 ray-tracing API (an acceleration structure's inputs: geometry descs with their vertex and
//! index buffers for a bottom level, instance descs for a top level, build or refit, postbuild queries). The library
//! turns each call into compute dispatches of its own, which `crate::memory`, `crate::sizes` and `crate::pipeline`
//! drop or run. Until now the layer saw only those dispatches. With the switch set, the title's imports of three
//! exports are bound to the wrappers here, which read the descriptions out of the title's memory, add them to a
//! census and call the library's own method with the title's arguments, unchanged. Nothing is bound without the
//! switch, so a default run is as it was.
//!
//! What the census is for (`tasks/rtb1.md`): any plan that builds or keeps real structures on an 8 GB card needs to
//! know, before a line of it is written, how many structures the title builds, refits and unpacks a frame, how many
//! triangles and vertices they hold, how many instances the top level has and how many distinct structures there are.
//! No log said it. It works with the builder off (the title makes the calls either way; with the builder off the
//! dispatches they record are the ones that are dropped).
//!
//! The same wrappers carry the second job (`VICTORY_BVH_GEOMETRY_READY`, `crate::geoready`): with the builder on,
//! the unpack and the batched build name the index, vertex and transform buffers of their triangle geometries,
//! which no root argument of the builder's dispatches names, so that the host makes their pages ready at the next
//! dispatch. Without the builder the wrappers are not bound for it.
//!
//! The layouts are the D3D12 ray-tracing API's own (public: `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`,
//! `D3D12_RAYTRACING_GEOMETRY_DESC`); the console's batched form is an array of 80-byte elements that start with the
//! standard desc. The idea of wrapping these exports, and the three symbols, are VIctory-NVIDIA's (`dxr.rs`,
//! trustno1-coder/VIctory-NVIDIA, GPL-3.0-or-later, where the sizes the title reads are answered at the call); this
//! is written again from the API's layouts, and only counts.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
const BATCHED_SYMBOL: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X`: unpacks structures that ship packed.
const REHYDRATE_SYMBOL: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
const PREBUILD_SYMBOL: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination, inputs (24), source, scratch.
const DESC: usize = 48;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
const GEOMETRY: usize = 56;
/// One element of the batched build's array: the standard desc, then the postbuild descs' count and address.
const ELEMENT: usize = 80;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`.
const PERFORM_UPDATE: u32 = 0x20;
/// The most elements, and the most geometries of one structure, read from one call.
const MOST: usize = 4096;
/// The most distinct destinations kept in a window.
const DISTINCT: usize = 1 << 16;
/// How often a line is said.
const EVERY: Duration = Duration::from_secs(10);

/// `VICTORY_BVH_CALLS`'s text: on only for `1`.
fn parse_asked(text: Option<&str>) -> bool {
    text.is_some_and(|t| t.trim() == "1")
}

/// Whether the calls are counted in this run (read once, when the title's imports are bound).
fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_asked(std::env::var("VICTORY_BVH_CALLS").ok().as_deref()))
}

fn dword(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn qword(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

/// `DXGI_FORMAT_R16_UINT`: the other index format is 32 bits.
const INDEX_16: u32 = 57;

/// A build desc's fields that the census reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Desc {
    dest: u64,
    top: bool,
    flags: u32,
    /// Instances, or geometry descs.
    count: u32,
    /// The geometry descs are an array of pointers.
    pointers: bool,
    descs: u64,
    source: u64,
}

impl Desc {
    /// The desc at the start of `bytes`, if it can be one: the addresses of a structure are 256-byte aligned and
    /// below 2^40, an update names its source.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let d = Self {
            dest: qword(bytes, 0)?,
            top: match dword(bytes, 8)? {
                0 => true,
                1 => false,
                _ => return None,
            },
            flags: dword(bytes, 12)?,
            count: dword(bytes, 16)?,
            pointers: match dword(bytes, 20)? {
                0 => false,
                1 => true,
                _ => return None,
            },
            descs: qword(bytes, 24)?,
            source: qword(bytes, 32)?,
        };
        let address = |a: u64| a != 0 && a < 1 << 40 && a.is_multiple_of(256);
        (address(d.dest)
            && d.flags < 0x100
            && d.count < 1 << 24
            && (d.count == 0 || d.descs != 0)
            && (d.source == 0 || address(d.source))
            && (d.flags & PERFORM_UPDATE == 0 || d.source != 0))
            .then_some(d)
    }
}

/// What the census keeps of one geometry desc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    triangles: bool,
    indices: u32,
    vertices: u32,
    stride: u64,
    /// The `DXGI_FORMAT` of the indices, and the addresses of the transform, the indices and the vertices (0: none).
    index_format: u32,
    transform: u64,
    index_buffer: u64,
    vertex_buffer: u64,
}

impl Geometry {
    fn parse(bytes: &[u8]) -> Option<Self> {
        match dword(bytes, 0)? {
            0 => Some(Self {
                triangles: true,
                indices: dword(bytes, 24)?,
                vertices: dword(bytes, 28)?,
                stride: qword(bytes, 48)?,
                index_format: dword(bytes, 16)?,
                transform: qword(bytes, 8)?,
                index_buffer: qword(bytes, 32)?,
                vertex_buffer: qword(bytes, 40)?,
            }),
            1 => Some(Self {
                triangles: false,
                indices: 0,
                vertices: 0,
                stride: 0,
                index_format: 0,
                transform: 0,
                index_buffer: 0,
                vertex_buffer: 0,
            }),
            _ => None,
        }
    }

    /// The buffers a triangle geometry reads, as (address, bytes): the transform (48 bytes), the indices
    /// (`indices` of their size) and the vertices (the larger of `vertices` and `indices`, of the stride), the
    /// last two with 64 KiB to spare, each at most 16 MiB. Procedural geometries name nothing.
    fn ranges(&self, out: &mut Vec<(u64, u64)>) {
        use crate::geoready::{TRANSFORM, run};
        if !self.triangles {
            return;
        }
        if self.transform != 0 {
            out.push((self.transform, TRANSFORM));
        }
        if self.indices > 0 && self.index_buffer != 0 {
            let size = if self.index_format == INDEX_16 { 2 } else { 4 };
            out.push((self.index_buffer, run(u64::from(self.indices), size)));
        }
        if self.vertex_buffer != 0 {
            let count = u64::from(self.vertices.max(self.indices));
            out.push((self.vertex_buffer, run(count, self.stride)));
        }
    }

    /// The triangles it holds: an indexed geometry's indices over three, else its vertices over three.
    fn triangle_count(&self) -> u64 {
        if !self.triangles {
            return 0;
        }
        u64::from(if self.indices > 0 {
            self.indices
        } else {
            self.vertices
        }) / 3
    }
}

/// Title memory: `len` bytes at `at`, when they can be read.
type Read<'a> = &'a dyn Fn(u64, usize) -> Option<Vec<u8>>;

/// The geometry descs of a bottom-level `desc`, all or none.
fn geometries(read: Read, desc: &Desc) -> Option<Vec<Geometry>> {
    let n = desc.count as usize;
    if desc.top || n == 0 || n > MOST {
        return None;
    }
    if desc.pointers {
        let pointers = read(desc.descs, 8 * n)?;
        (0..n)
            .map(|k| Geometry::parse(&read(qword(&pointers, 8 * k)?, GEOMETRY)?))
            .collect()
    } else {
        read(desc.descs, GEOMETRY * n)?
            .chunks_exact(GEOMETRY)
            .map(Geometry::parse)
            .collect()
    }
}

/// The buffers named by the triangle geometries of the bottom-level descs of a call of `n` elements of `stride`
/// bytes at `descs`, as (address, bytes). What cannot be read or is not a desc names nothing.
fn geometry_ranges(read: Read, n: u32, descs: u64, stride: usize) -> Vec<(u64, u64)> {
    let n = (n as usize).min(MOST);
    let Some(all) = read(descs, stride * n) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for bytes in all.chunks_exact(stride) {
        let Some(desc) = Desc::parse(bytes) else {
            continue;
        };
        if let Some(all) = geometries(read, &desc) {
            all.iter().for_each(|g| g.ranges(&mut out));
        }
    }
    out
}

/// What the calls of one kind asked for in a window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Census {
    calls: u64,
    elements: u64,
    /// Elements whose desc could not be read or is not a desc.
    unparsed: u64,
    bottom: u64,
    top: u64,
    /// Refits (`PERFORM_UPDATE`).
    updates: u64,
    geometries: u64,
    /// Bottom-level elements whose geometry descs could not be read.
    geometry_unread: u64,
    triangles: u64,
    vertices: u64,
    vertex_bytes: u64,
    instances: u64,
    /// Postbuild descs asked for (the batched form).
    postbuilds: u64,
}

impl Census {
    /// One element of a call: the desc at the start of `bytes` (and, in the batched form, the postbuild count after
    /// it). Returns the destination when the desc parsed.
    fn element(&mut self, read: Read, bytes: &[u8], batched: bool) -> Option<u64> {
        self.elements += 1;
        let Some(desc) = Desc::parse(bytes) else {
            self.unparsed += 1;
            return None;
        };
        if batched {
            self.postbuilds += u64::from(dword(bytes, 48).unwrap_or(0));
        }
        if desc.flags & PERFORM_UPDATE != 0 {
            self.updates += 1;
        }
        if desc.top {
            self.top += 1;
            self.instances += u64::from(desc.count);
            return Some(desc.dest);
        }
        self.bottom += 1;
        match geometries(read, &desc) {
            Some(all) => {
                for g in &all {
                    self.geometries += 1;
                    self.triangles += g.triangle_count();
                    self.vertices += u64::from(g.vertices);
                    self.vertex_bytes += u64::from(g.vertices) * g.stride;
                }
            }
            None => self.geometry_unread += 1,
        }
        Some(desc.dest)
    }

    /// A call of `n` elements of `stride` bytes at `descs`.
    fn call(
        &mut self,
        read: Read,
        n: u32,
        descs: u64,
        stride: usize,
        batched: bool,
        seen: &mut HashSet<u64>,
    ) {
        self.calls += 1;
        let n = (n as usize).min(MOST);
        let Some(all) = read(descs, stride * n) else {
            self.elements += n as u64;
            self.unparsed += n as u64;
            return;
        };
        for bytes in all.chunks_exact(stride) {
            if let Some(dest) = self.element(read, bytes, batched)
                && seen.len() < DISTINCT
            {
                seen.insert(dest);
            }
        }
    }
}

/// The census of a window and when it began.
struct State {
    since: Instant,
    frame: u64,
    batched: Census,
    rehydrate: Census,
    prebuild: u64,
    prebuild_with_stream: u64,
    /// Destinations of the window's builds and unpackings, and of the builds alone.
    seen: HashSet<u64>,
    built: HashSet<u64>,
    said_first: bool,
}

impl State {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            frame: crate::frame::current(),
            batched: Census::default(),
            rehydrate: Census::default(),
            prebuild: 0,
            prebuild_with_stream: 0,
            seen: HashSet::new(),
            built: HashSet::new(),
            said_first: false,
        }
    }

    /// Says the window when it is over, and starts the next.
    fn report_if_due(&mut self) {
        if !self.said_first {
            self.said_first = true;
            tracing::info!(
                "structure builder calls: the title's calls to its builder are counted (VICTORY_BVH_CALLS=1)"
            );
        }
        let seconds = self.since.elapsed();
        if seconds < EVERY {
            return;
        }
        let frames = crate::frame::current().saturating_sub(self.frame).max(1);
        let (b, r) = (&self.batched, &self.rehydrate);
        tracing::info!(
            seconds = seconds.as_secs(),
            frames,
            calls = b.calls,
            elements = b.elements,
            unparsed = b.unparsed,
            bottom = b.bottom,
            top = b.top,
            refits = b.updates,
            geometries = b.geometries,
            geometry_unread = b.geometry_unread,
            triangles = b.triangles,
            vertices = b.vertices,
            vertex_mb = b.vertex_bytes >> 20,
            instances = b.instances,
            postbuilds = b.postbuilds,
            distinct_built = self.built.len(),
            "structure builder calls: builds in the window (a frame has 1/frames of each)"
        );
        tracing::info!(
            calls = r.calls,
            unpacked = r.elements,
            unparsed = r.unparsed,
            geometries = r.geometries,
            geometry_unread = r.geometry_unread,
            triangles = r.triangles,
            vertices = r.vertices,
            vertex_mb = r.vertex_bytes >> 20,
            distinct_built_or_unpacked = self.seen.len(),
            prebuild_calls = self.prebuild,
            prebuild_with_stream = self.prebuild_with_stream,
            "structure builder calls: unpackings and size questions in the window"
        );
        *self = Self {
            said_first: true,
            ..Self::new()
        };
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Runs `f` on the census. A fault inside is a lost sample, never the title's.
fn note(f: impl FnOnce(&mut State)) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(State::new);
        f(state);
        state.report_if_due();
    }));
}

/// `len` bytes of committed title memory at `at`, if they can be read.
fn title_bytes(at: u64, len: usize) -> Option<Vec<u8>> {
    use crate::rawread::{self, Site};
    if at == 0 || len == 0 || !rawread::committed(Site::Bvh, at as usize, len) {
        return None;
    }
    // Read while the title's calling thread is in one of the wrappers below, which keeps nothing mapped: the
    // guarded read fails if a page went since the check.
    rawread::read_array::<u8>(Site::Bvh, at as usize, len)
}

/// The library's own methods, where the title's imports pointed, by [`BATCHED`], [`REHYDRATE`] and [`PREBUILD`].
static REAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
const BATCHED: usize = 0;
const REHYDRATE: usize = 1;
const PREBUILD: usize = 2;

/// Names the buffers of the geometries of a call to the host (`crate::geoready`), when that is asked for. A
/// fault inside is a lost sample, never the title's.
fn name_geometry(n: u32, descs: *const c_void, stride: usize) {
    if !crate::geoready::on() {
        return;
    }
    let descs = descs as u64;
    let _ = std::panic::catch_unwind(|| {
        crate::geoready::name(&geometry_ranges(&title_bytes, n, descs, stride));
    });
}

extern "system" fn batched(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void) {
    if asked() {
        note(|s| {
            let State {
                batched,
                seen,
                built,
                ..
            } = s;
            let mut here = HashSet::new();
            batched.call(&title_bytes, n, descs as u64, ELEMENT, true, &mut here);
            built.extend(here.iter().copied());
            seen.extend(here);
        });
    }
    name_geometry(n, descs, ELEMENT);
    let real = REAL[BATCHED].load(Relaxed);
    if real != 0 {
        // SAFETY: the method the title imported, with the title's arguments.
        let real: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void) =
            unsafe { std::mem::transmute(real) };
        real(this, list, n, descs);
    }
}

extern "system" fn rehydrate(
    this: *mut c_void,
    list: *mut c_void,
    n: u32,
    descs: *const c_void,
    sizes: *const u64,
) -> i32 {
    if asked() {
        note(|s| {
            let State {
                rehydrate, seen, ..
            } = s;
            rehydrate.call(&title_bytes, n, descs as u64, DESC, false, seen);
        });
    }
    name_geometry(n, descs, DESC);
    let real = REAL[REHYDRATE].load(Relaxed);
    if real == 0 {
        return 0;
    }
    // SAFETY: the method the title imported, with the title's arguments.
    let real: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const u64) -> i32 =
        unsafe { std::mem::transmute(real) };
    real(this, list, n, descs, sizes)
}

extern "system" fn prebuild(
    this: *mut c_void,
    inputs: *const c_void,
    stream: *const c_void,
    info: *mut u64,
) {
    note(|s| {
        s.prebuild += 1;
        s.prebuild_with_stream += u64::from(!stream.is_null());
    });
    let real = REAL[PREBUILD].load(Relaxed);
    if real != 0 {
        // SAFETY: the method the title imported, with the title's arguments.
        let real: extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut u64) =
            unsafe { std::mem::transmute(real) };
        real(this, inputs, stream, info);
    }
}

/// Whether export `which` is bound to a wrapper: the census (`VICTORY_BVH_CALLS=1`) counts all three, the naming of
/// geometry buffers (`geometry`: `VICTORY_BVH_GEOMETRY_READY` with the builder on) needs the two that take descs.
fn binds(census: bool, geometry: bool, which: usize) -> bool {
    census || (geometry && which != PREBUILD)
}

/// What the title's import of `symbol` from the builder library, which is at `real`, is bound to: the wrapper, when
/// `VICTORY_BVH_CALLS=1` asks for the census or the builder is on with the geometry naming (the default then) and the
/// symbol is one of those it needs; else `None` (bound as before).
pub fn hook(symbol: &str, real: usize) -> Option<usize> {
    let (which, wrapper) = match symbol {
        BATCHED_SYMBOL => (BATCHED, batched as *const () as usize),
        REHYDRATE_SYMBOL => (REHYDRATE, rehydrate as *const () as usize),
        PREBUILD_SYMBOL => (PREBUILD, prebuild as *const () as usize),
        _ => return None,
    };
    if !binds(asked(), crate::geoready::on(), which) {
        return None;
    }
    REAL[which].store(real, Relaxed);
    tracing::info!(
        which,
        census = asked(),
        geometry = crate::geoready::on(),
        "structure builder calls: an import of the title's builder goes through a wrapper (VICTORY_BVH_CALLS, VICTORY_BVH_GEOMETRY_READY)"
    );
    Some(wrapper)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regions of pretend title memory: `(base, bytes)`.
    struct Memory(Vec<(u64, Vec<u8>)>);

    impl Memory {
        fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
            self.0.iter().find_map(|(base, bytes)| {
                let from = at.checked_sub(*base)? as usize;
                bytes.get(from..from + len).map(<[u8]>::to_vec)
            })
        }
    }

    fn put(bytes: &mut [u8], at: usize, value: u64, width: usize) {
        bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }

    fn desc_bytes(
        dest: u64,
        top: bool,
        flags: u32,
        count: u32,
        pointers: bool,
        descs: u64,
        source: u64,
    ) -> Vec<u8> {
        let mut b = vec![0u8; DESC];
        put(&mut b, 0, dest, 8);
        put(&mut b, 8, u64::from(!top), 4);
        put(&mut b, 12, u64::from(flags), 4);
        put(&mut b, 16, u64::from(count), 4);
        put(&mut b, 20, u64::from(pointers), 4);
        put(&mut b, 24, descs, 8);
        put(&mut b, 32, source, 8);
        b
    }

    fn triangles(indices: u32, vertices: u32, stride: u64) -> Vec<u8> {
        let mut g = vec![0u8; GEOMETRY];
        put(&mut g, 24, u64::from(indices), 4);
        put(&mut g, 28, u64::from(vertices), 4);
        put(&mut g, 48, stride, 8);
        g
    }

    /// A triangle geometry with its buffers: transform, index format and buffer, vertex buffer.
    fn with_buffers(
        mut g: Vec<u8>,
        transform: u64,
        format: u32,
        indices_at: u64,
        vertices_at: u64,
    ) -> Vec<u8> {
        put(&mut g, 8, transform, 8);
        put(&mut g, 16, u64::from(format), 4);
        put(&mut g, 32, indices_at, 8);
        put(&mut g, 40, vertices_at, 8);
        g
    }

    fn element(desc: &[u8], postbuilds: u32) -> Vec<u8> {
        let mut e = desc.to_vec();
        e.resize(ELEMENT, 0);
        put(&mut e, 48, u64::from(postbuilds), 4);
        e
    }

    #[test]
    fn a_bottom_level_build_is_counted_by_its_geometry() {
        let geometry = [triangles(300, 120, 12), triangles(0, 90, 12)].concat();
        let memory = Memory(vec![(0x7_0000_0000, geometry)]);
        let desc = desc_bytes(0xd_0000_0100, false, 0, 2, false, 0x7_0000_0000, 0);
        let mut c = Census::default();
        let mut seen = HashSet::new();
        c.call(
            &|a, n| memory.read(a, n),
            1,
            0x9_0000_0000,
            ELEMENT,
            true,
            &mut seen,
        );
        // No memory at the call's address: the element is not read.
        assert_eq!((c.calls, c.elements, c.unparsed), (1, 1, 1));
        let memory = Memory(vec![
            (
                0x7_0000_0000,
                [triangles(300, 120, 12), triangles(0, 90, 12)].concat(),
            ),
            (0x9_0000_0000, element(&desc, 2)),
        ]);
        let mut c = Census::default();
        c.call(
            &|a, n| memory.read(a, n),
            1,
            0x9_0000_0000,
            ELEMENT,
            true,
            &mut seen,
        );
        assert_eq!((c.bottom, c.top, c.updates, c.unparsed), (1, 0, 0, 0));
        assert_eq!((c.geometries, c.triangles, c.vertices), (2, 100 + 30, 210));
        assert_eq!(c.vertex_bytes, 210 * 12);
        assert_eq!(c.postbuilds, 2);
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [0xd_0000_0100]);
    }

    #[test]
    fn a_refit_and_a_top_level_build_are_told_apart() {
        let geometry = triangles(30, 12, 16);
        let memory = Memory(vec![(0x7_0000_0000, geometry)]);
        let refit = desc_bytes(
            0xd_0000_0200,
            false,
            PERFORM_UPDATE,
            1,
            false,
            0x7_0000_0000,
            0xd_0000_0200,
        );
        let top = desc_bytes(0xd_0000_0400, true, 0, 500, false, 0x6_0000_0000, 0);
        let both = [element(&refit, 0), element(&top, 0)].concat();
        let memory = Memory(vec![
            (0x7_0000_0000, memory.0[0].1.clone()),
            (0x9_0000_0000, both),
        ]);
        let mut c = Census::default();
        let mut seen = HashSet::new();
        c.call(
            &|a, n| memory.read(a, n),
            2,
            0x9_0000_0000,
            ELEMENT,
            true,
            &mut seen,
        );
        assert_eq!((c.bottom, c.top, c.updates, c.instances), (1, 1, 1, 500));
        assert_eq!((c.geometries, c.triangles), (1, 10));
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn geometry_descs_named_by_pointers_are_followed() {
        let mut array = Vec::new();
        array.extend_from_slice(&0x7_0000_1000u64.to_le_bytes());
        array.extend_from_slice(&0x7_0000_2000u64.to_le_bytes());
        let memory = Memory(vec![
            (0x6_0000_0000, array),
            (0x7_0000_1000, triangles(60, 20, 8)),
            (0x7_0000_2000, triangles(0, 30, 8)),
        ]);
        let desc = Desc::parse(&desc_bytes(
            0xd_0000_0100,
            false,
            0,
            2,
            true,
            0x6_0000_0000,
            0,
        ))
        .expect("a desc");
        let all = geometries(&|a, n| memory.read(a, n), &desc).expect("both read");
        assert_eq!(
            all.iter().map(Geometry::triangle_count).sum::<u64>(),
            20 + 10
        );
        // One geometry that cannot be read makes the structure's geometry unread, not partly counted.
        let missing = Memory(vec![
            (0x6_0000_0000, memory.0[0].1.clone()),
            (0x7_0000_1000, triangles(60, 20, 8)),
        ]);
        assert_eq!(geometries(&|a, n| missing.read(a, n), &desc), None);
    }

    #[test]
    fn what_is_not_a_desc_is_counted_and_nothing_more() {
        let none = |_: u64, _: usize| -> Option<Vec<u8>> { None };
        let mut c = Census::default();
        let mut seen = HashSet::new();
        // Misaligned destination, a refit with no source, an input kind that is neither level.
        let bad = [
            desc_bytes(0xd_0000_0101, false, 0, 1, false, 0x7_0000_0000, 0),
            desc_bytes(
                0xd_0000_0200,
                false,
                PERFORM_UPDATE,
                1,
                false,
                0x7_0000_0000,
                0,
            ),
            {
                let mut b = desc_bytes(0xd_0000_0300, false, 0, 1, false, 0x7_0000_0000, 0);
                put(&mut b, 8, 7, 4);
                b
            },
        ];
        for b in &bad {
            assert_eq!(c.element(&none, b, false), None);
        }
        assert_eq!((c.elements, c.unparsed, c.bottom, c.top), (3, 3, 0, 0));
        // A call that names more elements than the most reads at most that many, and a failed read counts them all.
        c.call(&none, u32::MAX, 0x9_0000_0000, ELEMENT, true, &mut seen);
        assert_eq!(c.elements, 3 + MOST as u64);
        assert!(seen.is_empty());
        // Short bytes are no desc.
        assert_eq!(Desc::parse(&[0u8; 20]), None);
        assert_eq!(Geometry::parse(&[0u8; 20]), None);
    }

    #[test]
    fn only_a_one_asks_for_the_counter() {
        assert!(!parse_asked(None));
        assert!(!parse_asked(Some("")));
        assert!(!parse_asked(Some("0")));
        assert!(!parse_asked(Some("true")));
        assert!(parse_asked(Some("1")));
        assert!(parse_asked(Some(" 1 ")));
    }

    #[test]
    fn the_three_symbols_are_different_methods_of_the_builder() {
        let all = [BATCHED_SYMBOL, REHYDRATE_SYMBOL, PREBUILD_SYMBOL];
        assert!(all.iter().all(|s| s.contains("@XboxBvhBuilder@@")));
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), 3);
        // Without the switch nothing is bound (the test environment does not set it).
        assert_eq!(hook(BATCHED_SYMBOL, 1), None);
    }

    const T: u64 = 0x5_0000_0000;
    const I: u64 = 0x5_1000_0000;
    const V: u64 = 0x5_2000_0000;

    #[test]
    fn a_triangle_geometry_names_its_transform_indices_and_vertices() {
        use crate::geoready::{CAP, SLACK, TRANSFORM};
        // 32-bit indices, the layout's 56-byte geometry.
        let g = Geometry::parse(&with_buffers(triangles(300, 120, 12), T, 42, I, V)).unwrap();
        let mut out = Vec::new();
        g.ranges(&mut out);
        // More indices than vertices: the vertex run is as long as the indices.
        assert_eq!(
            out,
            [(T, TRANSFORM), (I, 300 * 4 + SLACK), (V, 300 * 12 + SLACK)]
        );
        // 16-bit indices, more vertices than indices, no transform.
        let g = Geometry::parse(&with_buffers(triangles(30, 500, 16), 0, INDEX_16, I, V)).unwrap();
        out.clear();
        g.ranges(&mut out);
        assert_eq!(out, [(I, 30 * 2 + SLACK), (V, 500 * 16 + SLACK)]);
        // No indices: vertices alone, whatever the index buffer says.
        let g = Geometry::parse(&with_buffers(triangles(0, 90, 12), 0, 0, I, V)).unwrap();
        out.clear();
        g.ranges(&mut out);
        assert_eq!(out, [(V, 90 * 12 + SLACK)]);
        // Each run is capped at 16 MiB.
        let g = Geometry::parse(&with_buffers(
            triangles(u32::MAX, u32::MAX, 64),
            T,
            42,
            I,
            V,
        ))
        .unwrap();
        out.clear();
        g.ranges(&mut out);
        assert_eq!(out, [(T, TRANSFORM), (I, CAP), (V, CAP)]);
        // A procedural geometry names nothing.
        let mut aabbs = vec![0u8; GEOMETRY];
        put(&mut aabbs, 0, 1, 4);
        out.clear();
        Geometry::parse(&aabbs).unwrap().ranges(&mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn the_ranges_of_a_call_come_from_its_bottom_levels_only() {
        use crate::geoready::{SLACK, TRANSFORM};
        let geometry = with_buffers(triangles(60, 20, 12), T, 42, I, V);
        let bottom = desc_bytes(0xd_0000_0100, false, 0, 1, false, 0x7_0000_0000, 0);
        let top = desc_bytes(0xd_0000_0400, true, 0, 5, false, 0x6_0000_0000, 0);
        let junk = desc_bytes(0xd_0000_0101, false, 0, 1, false, 0x7_0000_0000, 0);
        let memory = Memory(vec![
            (0x7_0000_0000, geometry),
            (
                0x9_0000_0000,
                [element(&bottom, 0), element(&top, 0), element(&junk, 0)].concat(),
            ),
        ]);
        let read = |a: u64, n: usize| memory.read(a, n);
        assert_eq!(
            geometry_ranges(&read, 3, 0x9_0000_0000, ELEMENT),
            [(T, TRANSFORM), (I, 60 * 4 + SLACK), (V, 60 * 12 + SLACK)]
        );
        // The unpack's elements are the plain 48-byte descs.
        let memory = Memory(vec![
            (0x7_0000_0000, memory.0[0].1.clone()),
            (0x9_0000_0000, [bottom.clone(), bottom].concat()),
        ]);
        let read = |a: u64, n: usize| memory.read(a, n);
        assert_eq!(geometry_ranges(&read, 2, 0x9_0000_0000, DESC).len(), 6);
        // Nothing readable, nothing named.
        let none = |_: u64, _: usize| -> Option<Vec<u8>> { None };
        assert!(geometry_ranges(&none, 2, 0x9_0000_0000, DESC).is_empty());
    }

    #[test]
    fn the_wrappers_are_bound_for_the_census_or_for_the_geometry_with_the_builder() {
        use crate::geoready::from_parts;
        // The census binds all three.
        for which in [BATCHED, REHYDRATE, PREBUILD] {
            assert!(!binds(false, false, which));
            assert!(binds(true, false, which));
        }
        // The geometry naming needs the two that take descs, not the size question.
        assert!(binds(false, true, BATCHED));
        assert!(binds(false, true, REHYDRATE));
        assert!(!binds(false, true, PREBUILD));
        // With the builder off the naming is off, whatever the switch says; with it on it is the default.
        assert!(!binds(false, from_parts(false, None), BATCHED));
        assert!(!binds(false, from_parts(false, Some("1")), REHYDRATE));
        assert!(binds(false, from_parts(true, None), BATCHED));
        assert!(!binds(false, from_parts(true, Some("0")), BATCHED));
    }

    /// The geometry reads of the title's calling thread against title memory that is not there (a placeholder), or went
    /// since the check: no bytes, no fault.
    #[test]
    fn title_bytes_of_a_placeholder_are_none_and_do_not_fault() {
        use crate::rawread::placeholder::{PAGE, Region};
        assert_eq!(title_bytes(0, 8), None);
        let placeholder = Region::reserved(2);
        assert_eq!(title_bytes(placeholder.0 as u64, 64), None);
        let memory = Region::committed(2, 3);
        assert_eq!(title_bytes(memory.0 as u64 + 8, 16), Some(vec![3u8; 16]));
        // The read spans a page that is gone: the check says no.
        memory.decommit(1);
        assert_eq!(title_bytes((memory.0 + PAGE - 8) as u64, 16), None);
        assert_eq!(
            title_bytes((memory.0 + PAGE - 8) as u64, 8),
            Some(vec![3u8; 8])
        );
    }
}

//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
///
/// `VICTORY_R11G11B10_AS_F16=1` (BAND2, off): the same for R11G11B10_FLOAT (26), which every
/// host GPU renders to and writes, so the host is not refusing it. The indirect light keeps
/// its volumes in that format and writes each one back over itself every frame through
/// filters; how a GPU rounds a float to 11 and 10 bits (D3D leaves it open: truncation is
/// allowed) decides whether such a loop holds its values or sheds a unit in the last place
/// a frame. 16-bit float RGBA stands in: more mantissa than either, rounded to nearest.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 4] = [(86, 28), (115, 28), (67, 10), (26, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 4]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                if f == 26 {
                    let asked = crate::switch::on("VICTORY_R11G11B10_AS_F16");
                    if asked {
                        tracing::info!(format = f, stand_in = to, "VICTORY_R11G11B10_AS_F16: R11G11B10 targets and volumes are made in 16-bit float RGBA");
                    }
                    return asked;
                }
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Whether `this` is a title texture of R11G11B10_FLOAT whose host copy stands in for it in 16-bit float RGBA
/// (`VICTORY_R11G11B10_AS_F16`): what the title copies into it in its own format is converted ([`crate::standin`]).
#[cfg(windows)]
pub(crate) fn stands_in_r11g11b10(this: This) -> bool {
    !this.is_null() && pc_format(resource(this).desc.format) == 26 && stands_in(this)
}

/// Whether `this` is a title texture of R11G11B10_FLOAT whose host copy is of that format too (not a stand-in).
#[cfg(windows)]
pub(crate) fn holds_r11g11b10(this: This) -> bool {
    !this.is_null()
        && pc_format(resource(this).desc.format) == 26
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 == 26)
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    // Written and read by the frame's depth passes: the last the system moves (`VICTORY_VRAM_HOLD`).
    crate::vram::prioritize_resource(&host.device, &texture, crate::vram::Class::Max);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::vram::prioritize_resource(&host.device, &texture, crate::vram::Class::Max);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// A footprint of `format` (a DXGI format number), `size` texels (width, height, depth), its rows `row_pitch` bytes
    /// apart, at `offset` in its buffer.
    pub(crate) fn new(offset: u64, format: u32, size: [u32; 3], row_pitch: u32) -> PlacedFootprint {
        PlacedFootprint { offset, format, width: size[0], height: size[1], depth: size[2], row_pitch }
    }

    /// Its DXGI format number.
    pub(crate) fn format(&self) -> u32 {
        self.format
    }

    /// Its width, height and depth in texels.
    pub(crate) fn size(&self) -> [u32; 3] {
        [self.width, self.height, self.depth]
    }

    /// The bytes between its rows.
    pub(crate) fn row_pitch(&self) -> u32 {
        self.row_pitch
    }

    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // A heap opened on these pages (`crate::inplace`) keeps the memory from being freed: it goes when the lists
        // that hold it have run. If they never do, the memory is left: a free the system refuses would be worse.
        #[cfg(windows)]
        if crate::inplace::any_pinned() && crate::inplace::pinned_in(self.ptr.as_ptr() as u64, self.layout.size() as u64) {
            let (at, layout, attributes) = (self.ptr.as_ptr() as usize, self.layout, self.attributes);
            crate::inplace::free_later(at, layout.size(), Box::new(move || free_memory(at as *mut u8, layout, attributes)));
            return;
        }
        free_memory(self.ptr.as_ptr(), self.layout, self.attributes);
    }
}

/// Gives memory back to the allocator it came from.
fn free_memory(ptr: *mut u8, layout: Layout, attributes: Option<u64>) {
    match (attributes, ALLOCATOR.get()) {
        (Some(attributes), Some(&(_, free))) => free(ptr.cast(), attributes),
        // SAFETY: allocated in `Memory::new` with this layout.
        _ => unsafe { dealloc(ptr, layout) },
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// What the card holds of it level by level (`VICTORY_UPLOAD_LEVELS`, `crate::texture::levels`).
    pub(crate) levels: std::sync::Arc<crate::texture::levels::Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Its memory was asked for without waiting for the system (`VICTORY_TEX_RESIDENT_ASYNC`, RESID1) and the answer
    /// may not be in: lists sent after it was made wait for it on every queue, but no slot of a descriptor heap shows
    /// the texture until [`crate::host::Ticket::done`] ([`host_waits`], [`host_resident`]).
    pub(crate) pending: Option<crate::host::Ticket>,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if !detilable(layout) {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// Whether the host reads a texture of `layout` from title memory: every
/// layout with addresses. The XOR modes (`_X`, `_T`) are in unless
/// `VICTORY_XOR_UPLOAD=0` (the tile configuration they are laid out by is an
/// estimate, `victory_formats::texture::Gpu`); `SW_4KB_R_X` and multisampled
/// ones have no addresses.
pub(crate) fn detilable(layout: &victory_formats::texture::Layout) -> bool {
    layout.addressable() && (!layout.desc.swizzle.xor() || xor_upload())
}

/// `VICTORY_XOR_UPLOAD` is not `0`: the uploads of XOR modes ([`detilable`]).
pub(crate) fn xor_upload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_XOR_UPLOAD").as_deref() != Ok("0"))
}

/// `VICTORY_XOR_READBACK` is not `0`: the read-back of textures the title reads on the CPU lands in XOR modes too
/// (`crate::texback`; with `0` they are left as before the XOR addressing, nothing is landed). Symmetric to
/// [`xor_upload`], so that the pipe and packer count they are laid out by (an estimate) can be taken out of the
/// water by itself.
pub(crate) fn xor_readback() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| xor_readback_from(std::env::var("VICTORY_XOR_READBACK").ok().as_deref()))
}

fn xor_readback_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Whether a read-back lands in a texture of `layout`: any layout, but the XOR modes with the switch off.
pub(crate) fn lands_back(layout: &victory_formats::texture::Layout, xor: bool) -> bool {
    xor || !layout.desc.swizzle.xor()
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && match &*r.host.made.lock().unwrap_or_else(|e| e.into_inner()) {
            None => true,
            // Made, but its memory is on its way (`VICTORY_TEX_RESIDENT_ASYNC`): a slot written now waits for it.
            Some((host, _)) => host.pending.as_ref().is_some_and(|ticket| !ticket.done()),
        }
}

/// Textures whose memory was asked for without waiting (RESID1) and whose answer is not known to be in: the title's
/// resource (its address), the ticket, the bytes.
#[cfg(windows)]
static PENDING: std::sync::Mutex<Vec<(usize, crate::host::Ticket, u64)>> = std::sync::Mutex::new(Vec::new());

/// The bytes of the textures in [`PENDING`]: the card's use counts them while the system's own figure does not yet
/// ([`card_use`]).
#[cfg(windows)]
static PENDING_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a texture was ever asked for that way (so that [`host_resident`] costs nothing before the first).
#[cfg(windows)]
static PENDING_EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Textures asked for without waiting, those whose answer was in before their slots were made, those settled later
/// (their waiting slots made), the slot makers that had to wait for the answer (a draw reading the slot of a texture
/// made a moment ago), the microseconds they waited, the longest, and those that ran out of the bound.
#[cfg(windows)]
static ASYNC_TEXTURES: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// A texture `this` was made with its memory on its way: its waiting slots are made when the answer is in.
#[cfg(windows)]
fn note_pending(this: usize, ticket: crate::host::Ticket, bytes: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if ticket.done() {
        // (The system was quicker than the thread.)
        ASYNC_TEXTURES[1].fetch_add(1, Relaxed);
        crate::descriptor::texture_made(this);
    } else {
        PENDING_EVER.store(true, Relaxed);
        PENDING_BYTES.fetch_add(bytes, Relaxed);
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((this, ticket, bytes));
    }
    let n = ASYNC_TEXTURES[0].fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(500) {
        let waited = ASYNC_TEXTURES[3].load(Relaxed);
        tracing::info!(
            "textures made resident without a thread waiting for them (VICTORY_TEX_RESIDENT_ASYNC=1), since the start: {n}, \
             {} of them with the answer in before their slots were made; slots made before the answer was in: {waited} times, {:.1} ms, \
             the longest {:.1} ms, {} ran out of the bound; {} outstanding, {} MB",
            ASYNC_TEXTURES[1].load(Relaxed),
            ASYNC_TEXTURES[4].load(Relaxed) as f64 / 1000.0,
            ASYNC_TEXTURES[5].load(Relaxed) as f64 / 1000.0,
            ASYNC_TEXTURES[6].load(Relaxed),
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).len(),
            PENDING_BYTES.load(Relaxed) >> 20,
        );
    }
}

/// Makes the slots of the textures whose memory is there now (`crate::descriptor::make_waiting`, before a submission
/// runs: the slots that waited for them are made by it). Never waits for the lock.
#[cfg(windows)]
pub(crate) fn settle_pending() {
    use std::sync::atomic::Ordering::Relaxed;
    if !PENDING_EVER.load(Relaxed) {
        return;
    }
    let done: Vec<usize> = {
        let Ok(mut pending) = PENDING.try_lock() else {
            return;
        };
        if pending.is_empty() {
            return;
        }
        let mut done = Vec::new();
        pending.retain(|(this, ticket, bytes)| {
            if !ticket.done() {
                return true;
            }
            PENDING_BYTES.fetch_sub(*bytes, Relaxed);
            done.push(*this);
            false
        });
        done
    };
    ASYNC_TEXTURES[2].fetch_add(done.len() as u64, Relaxed);
    for this in done {
        crate::descriptor::texture_made(this);
    }
}

/// The bytes of textures whose memory the system has been asked for and has not answered.
#[cfg(windows)]
fn pending_bytes() -> u64 {
    PENDING_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the memory of the host copy of title texture `this` is resident, for a thread that is about to make a slot
/// of a descriptor heap show it (lists already in the air read those slots by index: a slot that shows memory the
/// system has not made resident is a page fault for them, which is what lost the device in runs n08, n11 and n15). True
/// at once for every texture but one asked for without waiting (`VICTORY_TEX_RESIDENT_ASYNC`) whose answer is not in
/// yet; for that one the thread waits for the system, at most the room bound (500 ms), and says `false` if that ran out:
/// the slot is not made. A texture no draw reads through a slot is never waited for by any thread.
#[cfg(windows)]
pub(crate) fn host_resident(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !PENDING_EVER.load(Relaxed) {
        return true;
    }
    let Some(copy) = made_copy(this) else {
        return true;
    };
    let Some(ticket) = &copy.pending else {
        return true;
    };
    if ticket.done() {
        return true;
    }
    let began = std::time::Instant::now();
    let bound = crate::degrade::bound(crate::degrade::Site::Resident).unwrap_or(std::time::Duration::from_millis(500));
    let there = ticket.wait(bound);
    let us = began.elapsed().as_micros() as u64;
    ASYNC_TEXTURES[3].fetch_add(1, Relaxed);
    ASYNC_TEXTURES[4].fetch_add(us, Relaxed);
    ASYNC_TEXTURES[5].fetch_max(us, Relaxed);
    if !there {
        ASYNC_TEXTURES[6].fetch_add(1, Relaxed);
    }
    there
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let _time = crate::opcost::time(crate::opcost::Op::Hosted);
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout with addresses
            // ([`detilable`], `crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| detilable(&t.planes[0].layout));
            // With the card short of room every such texture is made
            // level by level, whole in title memory or not: the levels
            // that do not fit get no memory ([`level_cap_for`]) and the
            // texture shows a lower mip, where a whole one took all of its
            // chain or was refused (a black texture).
            let squeezed = level_cap_lately() != u64::MAX;
            // A floor `crate::lodfeed` asked for: level by level whatever the size and the memory.
            let floor = floor_wanted(start);
            let partly = readable
                && (floor.is_some()
                    || bytes >= if squeezed { crate::tiles::SQUEEZED_FLOOR } else { crate::tiles::floor() })
                && (squeezed
                    || floor.is_some()
                    || !crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true).map(|(t, _)| t) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
                if let (Some(t), Some(floor)) = (tiled.as_ref(), floor) {
                    let _ = t.set_floor(floor);
                }
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        if shape_fits && r.host.placed.load(Relaxed) && held_only() && alias_of(this).is_none() {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
        }
        let texture = match texture {
            Some(texture) => Some((texture, None)),
            None => host_texture(&r.desc.from_level(base), r.host.state, clear),
        };
        let Some((texture, ticket)) = texture else {
            r.host.refused.store(true, Relaxed);
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        host.pending = ticket;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        let asked = host.pending.clone().map(|ticket| (ticket, host.bytes));
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs; those of a texture whose memory is on its way, once it is there
        // (`settle_pending`, which `make_waiting` runs first).
        match asked {
            None => crate::descriptor::texture_made(this as usize),
            Some((ticket, bytes)) => note_pending(this as usize, ticket, bytes),
        }
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    headroom(memory) > 0
}

/// The bytes the card's memory could take before the textures lose their tail floor (the headroom of [`room`] less the
/// floor [`tail_floor`] gives; negative: they have lost it), `i64::MAX` while nothing limits them. What the heat
/// thread's promotions of title memory to the card must leave the textures, with a margin (`crate::heat`).
#[cfg(windows)]
pub(crate) fn headroom_over_tail(memory: Option<[u64; 4]>) -> i64 {
    headroom(memory).saturating_sub(tail_floor(memory))
}

/// What the texture queue counts as the card's memory in use: the system's
/// number for this process, less what our own blocks of textures
/// ([`crate::pool::texture_room`]) and the heaps of tiles
/// ([`crate::tiles::spare`]) have free for the next texture, plus what is
/// kept for card copies of title buffers not made yet and for the render
/// targets of a world not made yet ([`targets_room_kept`]).
#[cfg(windows)]
fn card_use(used: u64) -> u64 {
    used.saturating_sub(crate::pool::texture_room().saturating_add(crate::tiles::spare()))
        + crate::shadow::card_room_kept()
        + targets_room_kept()
        // (Textures the system is still making resident: its figure of the use may not hold them yet, and a thread
        // that decides on the figure must not take the room a hundred times over: RESID1.)
        + pending_bytes()
}

/// The bytes of host copies of textures that may still be made before
/// [`room`] says no (negative: by how much it is past the line);
/// `i64::MAX` while nothing limits them (the floor, a limit not reached, a
/// card that reports no budget), `i64::MIN` past an explicit limit.
#[cfg(windows)]
fn headroom(memory: Option<[u64; 4]>) -> i64 {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return if filled < limit { i64::MAX } else { i64::MIN };
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return i64::MAX;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            let line = budget / 100 * room_percent();
            let net =
                i64::try_from(line).unwrap_or(i64::MAX).saturating_sub(i64::try_from(card_use(used)).unwrap_or(i64::MAX));
            // The free parts of the blocks and heaps count as room above; the card's whole use may not stand
            // past its budget by more than `VICTORY_VRAM_OVER_MB` (`VICTORY_VRAM_HOLD`).
            net.min(crate::vram::gross_room(budget, used))
        }
        None if filled < WITHOUT_BUDGET => i64::MAX,
        None => i64::MIN,
    }
}

/// The most bytes a level of a texture may take of the card for its tiles
/// (a 4096x4096 level of four bytes a texel is 64 MiB) while the card has
/// `headroom` bytes left to its line ([`room`]'s): `u64::MAX` for any, 0
/// for none. The levels of a texture that do not fit are left without
/// memory, and its views start at the first that has some (a lower mip: the
/// texture is blurred, not black). A card with room for 1.5 GB more asks
/// nothing of them; each 256 to 512 MB less takes the next size away, and
/// past the line a level of one tile and the packed small ones (the tail of
/// the chain: one tile of 64 KiB for a texture) still go in until the card
/// is [`TAIL_MB`] past it (TEXRES1: it was 128 MB, after which a new texture
/// got no level at all and showed black until the title let go of something).
#[cfg(any(windows, test))]
pub(crate) fn level_cap_for(headroom: i64) -> u64 {
    level_cap_within(headroom, -(TAIL_MB << 20))
}

/// Megabytes past its line the card may stand while textures still get the
/// tail of their chain, unless `VICTORY_TEXTURE_TAIL_MB` says another (0:
/// 128, as before TEXRES1).
#[cfg(any(windows, test))]
const TAIL_MB: i64 = 1024;

/// [`level_cap_for`] with the headroom at which the tail stops going in.
#[cfg(any(windows, test))]
pub(crate) fn level_cap_within(headroom: i64, tail_floor: i64) -> u64 {
    const MB: i64 = 1 << 20;
    match headroom {
        h if h >= 1536 * MB => u64::MAX,
        h if h >= 1024 * MB => 16 << 20,
        h if h >= 512 * MB => 4 << 20,
        h if h >= 256 * MB => 1 << 20,
        h if h > 0 => 256 << 10,
        h if h >= tail_floor.min(-128 * MB) => 64 << 10,
        _ => 0,
    }
}

/// The headroom under which no texture gets any level (the tail included):
/// [`TAIL_MB`] or `VICTORY_TEXTURE_TAIL_MB` past the line, but never more
/// than what keeps the card under 97 % of its budget, and never less than
/// 128 MB.
#[cfg(windows)]
fn tail_floor(memory: Option<[u64; 4]>) -> i64 {
    static MB: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    let asked = *MB.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_TAIL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .map_or(TAIL_MB, |mb| mb.clamp(0, 8192))
    });
    tail_floor_for(asked, memory.map(|[budget, ..]| budget), room_percent(), crate::room::backoff())
}

/// [`tail_floor`] for `asked` megabytes of tail, a card of `budget`, a line of `room_percent` of it and
/// `backoff` bytes of it not counted (`crate::room`: the budget is lowered while the card is in trouble, and the
/// line with it; the tail zone moves down by as much, so that a texture the card had room for the tail of is
/// still given it: blurred, not black).
#[cfg(any(windows, test))]
pub(crate) fn tail_floor_for(asked: i64, budget: Option<u64>, room_percent: u64, backoff: u64) -> i64 {
    let share = budget.map_or(i64::MAX, |budget| {
        i64::try_from(budget / 100 * 97u64.saturating_sub(room_percent)).unwrap_or(i64::MAX)
    });
    const LEAST: i64 = 128 << 20;
    let floor = if asked == 0 { -LEAST } else { -(asked << 20).min(share).max(LEAST) };
    floor.saturating_sub(i64::try_from(backoff).unwrap_or(i64::MAX))
}

/// [`level_cap_for`] for the card as it is now. `VICTORY_TEXTURE_SQUEEZE=0`:
/// any size while there is room, none without (as before).
#[cfg(windows)]
pub(crate) fn level_cap(memory: Option<[u64; 4]>) -> u64 {
    cap_at(headroom(memory), memory)
}

/// [`level_cap`] for a card with `headroom` bytes left to its line.
#[cfg(windows)]
fn cap_at(headroom: i64, memory: Option<[u64; 4]>) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SQUEEZE").is_none_or(|v| v != "0")) {
        level_cap_within(headroom, tail_floor(memory))
    } else if headroom > 0 {
        u64::MAX
    } else {
        0
    }
}

/// The cap of everyone ([`level_cap`]) and the cap a hot texture gets
/// ([`crate::priority::hot_cap`]) for a card with `memory`.
#[cfg(windows)]
pub(crate) fn hot_level_cap(memory: Option<[u64; 4]>) -> (u64, u64) {
    let headroom = headroom(memory);
    let cap = cap_at(headroom, memory);
    (cap, crate::priority::hot_cap(cap, headroom, crate::priority::Heat::Hot))
}

/// ROOM2 (`crate::roomprio`): for a texture on screen, with `global` the cap of everyone, the cap it is given and the
/// bytes of tiles the ceiling of the priority and its ledger leave to give it past that cap, for a card with `memory`.
#[cfg(windows)]
fn prio_state(memory: Option<[u64; 4]>, global: u64) -> (u64, u64) {
    let room_now = headroom(memory);
    let most = crate::roomprio::max_bytes();
    let lowest = crate::roomprio::floor(
        memory.map(|[budget, ..]| budget),
        room_percent(),
        crate::room::backoff(),
        crate::roomprio::ceiling_percent(),
        most,
    );
    (
        crate::roomprio::cap(global, room_now, lowest),
        crate::roomprio::room_for(room_now, lowest, crate::roomprio::HELD.free(most)),
    )
}

/// Whether a texture on screen whose smallest missing level takes `bytes` of tiles may be asked for again now: the
/// priority's cap takes it and the ceiling and the ledger have the room, for the card as it was at most a tenth of a
/// second ago ([`level_cap_lately`] says).
#[cfg(windows)]
pub(crate) fn may_grant_onscreen(bytes: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    crate::roomprio::acting() && {
        level_cap_lately();
        crate::roomprio::may_grant(bytes, LATE_PRIO[0].load(Relaxed), LATE_PRIO[1].load(Relaxed))
    }
}

/// The cap of a texture on screen and the room past the cap of everyone, as [`level_cap_lately`] last saw the card.
#[cfg(windows)]
static LATE_PRIO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a hot texture left short of levels under `cap` may be uploaded
/// again now: the card takes larger levels for it than it did
/// ([`crate::priority::hot_cap`]).
#[cfg(windows)]
pub(crate) fn may_retry_hot(cap: u64) -> bool {
    crate::priority::enabled() && {
        let headroom = headroom_lately();
        crate::priority::hot_cap(level_cap_lately(), headroom, crate::priority::Heat::Hot) > cap
    }
}

/// The room left to the card's line as it was at most a tenth of a second ago
/// ([`level_cap_lately`] makes it).
#[cfg(windows)]
pub(crate) fn headroom_lately() -> i64 {
    level_cap_lately();
    LATE_HEADROOM.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
static LATE_HEADROOM: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MAX);

/// Whether more host copies of textures may be made now: with levels on
/// demand while the card takes any level at all ([`level_cap_for`]: what
/// does not fit is left without memory), else while it has [`room`].
#[cfg(windows)]
pub(crate) fn may_make(memory: Option<[u64; 4]>) -> bool {
    if crate::tiles::wanted() { level_cap(memory) > 0 } else { room(memory) }
}

/// Whether a texture whose upload left held levels out under `cap` may be
/// uploaded again now: the card takes larger levels than it did then
/// (`now`). The card of a title this size sits past its line for the whole
/// run, so the old rule (`now` is `u64::MAX`, 1.5 GB of room) never held
/// after the load: a texture uploaded while the world loaded kept its
/// small levels for good, a different set of them in every run (the
/// banding of IMG1). `VICTORY_LEVELS_RETRY=0` brings the old rule back.
#[cfg(any(windows, test))]
pub(crate) fn retry_allowed(now: u64, cap: u64, steps: bool) -> bool {
    if steps { now > cap } else { now == u64::MAX }
}

/// [`retry_allowed`] for the card as it is now (see [`level_cap_lately`]).
#[cfg(windows)]
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_LEVELS_RETRY=0`: a question asked now of the card as it is
/// now; what it changes is which textures are uploaded again, so a phase may leave textures to the next that it
/// would have had in the other way: for the frame time, not for the picture of the run.)
pub(crate) fn may_retry(cap: u64) -> bool {
    // A texture left waiting by the cap on tile mappings (`crate::tilecap`) is asked again when the cap lets go.
    if cap & crate::tilecap::RETRY_BIT != 0 {
        return crate::tilecap::retry_ok(cap);
    }
    let steps = crate::ab::live_value!("VICTORY_LEVELS_RETRY", bool, crate::ab::unless_zero);
    retry_allowed(level_cap_lately(), cap, steps)
}

/// [`level_cap`] as it was at most a tenth of a second ago.
#[cfg(windows)]
pub(crate) fn level_cap_lately() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer.
    static AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let tenth = crate::host::now_ms() / 100 + 1;
    // The line of a decoration bake's pass is not the others' (RED1): not
    // taken from, nor left in, what they asked.
    if BAKE_ROOM.get() {
        let memory = crate::host::host().and_then(|h| h.video_memory());
        return cap_at(headroom(memory), memory);
    }
    if AT.load(Relaxed) == tenth {
        return CAP.load(Relaxed);
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    let headroom = headroom(memory);
    let cap = cap_at(headroom, memory);
    LATE_HEADROOM.store(headroom, Relaxed);
    if crate::roomprio::on() {
        let (prio_cap, room) = prio_state(memory, cap);
        LATE_PRIO[0].store(prio_cap, Relaxed);
        LATE_PRIO[1].store(room, Relaxed);
    }
    CAP.store(cap, Relaxed);
    AT.store(tenth, Relaxed);
    cap
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        // A card of 24 GB can spare 3 GB for them; on one of 8 the world's
        // own 1.4 GB of targets (run P2-3) left 1.7 GB of the 7 kept for
        // targets that were already made: a quarter of the budget at most.
        let quarter = crate::host::host().and_then(|h| h.video_memory()).map_or(u64::MAX, |[budget, ..]| budget / 4);
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or((3072u64 << 20).min(quarter), |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    // A world's targets are made and stay: once half of what is kept for
    // them is made and they have not grown for [`TARGETS_SETTLED_MS`], no
    // more are coming and the rest is room again.
    static SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    if SEEN[0].swap(targets, Relaxed) != targets {
        SEEN[1].store(now, Relaxed);
    }
    if targets >= most / 2 && now.saturating_sub(SEEN[1].load(Relaxed)) >= TARGETS_SETTLED_MS {
        return 0;
    }
    most.saturating_sub(targets)
}

/// How long the host copies a world renders to may stay the same size
/// before the room kept for more of them is given up ([`targets_room_kept`]).
#[cfg(windows)]
const TARGETS_SETTLED_MS: u64 = 20_000;

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
/// `VICTORY_ROOM_ENTRY_PERCENT` (0, off, by default) is the share used instead while the queue has a
/// backlog of 1,024 slots or more due (a world's first minutes), when it is above this one: the fluid
/// mode's 80 leaves the room a scene's first textures need for what the title lets go of a minute later.
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static ENTRY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let base = *PERCENT.get_or_init(|| {
        crate::defaults::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    });
    let entry = *ENTRY.get_or_init(|| {
        std::env::var("VICTORY_ROOM_ENTRY_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |percent| percent.clamp(50, 97))
    });
    let bake = if BAKE_ROOM.get() { bake_percent() } else { 0 };
    room_share(base, entry, ENTRY_BACKLOG.load(std::sync::atomic::Ordering::Relaxed), bake)
}

/// The share of the budget that is the line of the texture room: `base`
/// ([`room_percent`]), `entry` while the queue has a backlog and it is
/// above, and `bake` (0: none) for the pass ahead of a decoration bake
/// ([`bake_room`]) when that is above both.
#[cfg(any(windows, test))]
fn room_share(base: u64, entry: u64, backlog: bool, bake: u64) -> u64 {
    let share = if entry > base && backlog { entry } else { base };
    share.max(bake)
}

#[cfg(windows)]
thread_local! {
    /// The thread runs the pass ahead of a decoration bake ([`bake_room`]).
    static BAKE_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RED1: the share of the budget that is the line of the texture room for
/// the textures a decoration bake reads, `VICTORY_BAKE_ROOM_PERCENT` (50 to
/// 97; default 0: the bake's pass has the same line as any other; 97 is the
/// line of a run without the fluid mode's 80).
///
/// Off by default since integ/validation-35b: the 97 let the card run past
/// its budget (2,619 Streamline "out of VRAM (39)" warnings against 0, the
/// frame generation's inputs failing, p99 +38 %, REG1), and the texture
/// resolution fix alone cures the red jumpsuit (TR-1a/1b), so the best
/// measured option is the default. Kept for the A/B.
///
/// A decoration bake (the title's one-shot draws of posters, tints and
/// tattoos into textures of its own) samples the textures it picks by
/// index at that very draw and keeps what it drew for the scene: a texture
/// that had no host copy then, or no level (the card past its line, which
/// the fluid mode's 80 makes the card's state for the world's first
/// minutes), was drawn as nothing: the poster missing from the wall and
/// the jumpsuit without its tint (deep red) for the whole run, in some
/// processes and not in others, with the textures themselves complete a
/// minute later.
#[cfg(windows)]
fn bake_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_BAKE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |percent| if percent == 0 { 0 } else { percent.clamp(50, 97) })
    })
}

/// Until the guard drops, on this thread the line of the texture room is
/// the bake's ([`bake_percent`]).
#[cfg(windows)]
pub(crate) struct BakeRoom(bool);

#[cfg(windows)]
impl Drop for BakeRoom {
    fn drop(&mut self) {
        BAKE_ROOM.set(self.0);
    }
}

/// See [`BakeRoom`].
#[cfg(windows)]
pub(crate) fn bake_room() -> BakeRoom {
    BakeRoom(BAKE_ROOM.replace(true))
}

/// Whether this thread runs under [`bake_room`].
#[cfg(windows)]
pub(crate) fn in_bake_room() -> bool {
    BAKE_ROOM.get()
}

/// Whether the texture queue has a backlog of a scene's first minutes
/// (1,024 slots or more due: `draw.rs` `heap_textures`).
#[cfg(windows)]
static ENTRY_BACKLOG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The texture queue says whether it has a backlog (see
/// `VICTORY_ROOM_ENTRY_PERCENT`).
#[cfg(windows)]
pub(crate) fn set_entry_backlog(backlog: bool) {
    ENTRY_BACKLOG.store(backlog, std::sync::atomic::Ordering::Relaxed);
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    let_go_idle_looks(None);
}

/// [`let_go_idle`] for the sweep made in slices (`VICTORY_SWEEP_SLICE`): looks at `looks` textures of the table after the
/// cursor of the last call, and says whether the look is over (the cursor is back at the first, or the look is not made in
/// parts: the card's memory has a limit, which orders the textures by idle time and takes the longest idle first).
#[cfg(windows)]
pub(crate) fn let_go_idle_slice(looks: usize) -> bool {
    let_go_idle_looks(Some(looks.max(1)))
}

#[cfg(windows)]
fn let_go_idle_looks(slice: Option<usize>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return true;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = match memory {
        Some([budget, used, ..]) if keep => {
            crate::host::vram_keep(budget, card_use(used))
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let all = textures();
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    // (In slices of `looks` the cursor is kept whatever the idle time: the same textures are looked at, a part a call.)
    let part = if most != u64::MAX {
        0
    } else if let Some(looks) = slice {
        looks
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let cursor = most == u64::MAX && (slice.is_some() || part == PART);
    let from = if cursor { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let mut over = true;
    let began = std::time::Instant::now();
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if cursor {
            over = looked != part;
            FROM.store(if looked == part { at + 1 } else { 0 }, Relaxed);
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) || crate::texture::host_wrote(at) {
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    if cursor && looked == 0 {
        // (The table ended where the last look did: it begins again at the next.)
        FROM.store(0, Relaxed);
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
    over
}

/// The placed textures at title address `start`: their address as resources of the title and their description.
#[cfg(windows)]
fn placed_here(start: u64) -> Vec<(usize, [u32; 14])> {
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.range((start, [0u32; 14])..=(start, [u32::MAX; 14])).map(|(&(_, desc), &this)| (this, desc)).collect()
}

/// The placed textures at title address `start` are to be filled again from title memory with everything it holds
/// (their staging state goes; the caller forgets what the host copy holds, [`HostTexture::holds`]), and the slots
/// that view them are due: `crate::lodfeed` gives levels back that it took away. Returns how many textures.
#[cfg(windows)]
pub(crate) fn restage_at(start: u64) -> usize {
    let found = placed_here(start);
    let mut bytes = 0u64;
    for &(this, desc) in &found {
        crate::texture::unstage(this as This);
        bytes = bytes.max(placed_bytes(&desc).unwrap_or(0));
    }
    if !found.is_empty() {
        crate::descriptor::host::remapped(start as usize, bytes as usize);
    }
    found.len()
}

/// Floors (`crate::lodfeed`, VRAM4) asked for the placed textures at these title addresses: the first level the
/// next host copy is given tiles for. A copy made for one of them is made level by level (`crate::tiles`) whatever
/// its size and however much of its memory is mapped, and starts at its floor; it keeps it through the copies made
/// after it (a texture let go as idle, a block emptied by the compaction).
#[cfg(windows)]
static FLOORS: std::sync::Mutex<std::collections::BTreeMap<u64, u32>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The floor asked for the placed texture at `start`, if one is.
#[cfg(windows)]
pub(crate) fn floor_wanted(start: u64) -> Option<u32> {
    FLOORS.lock().unwrap_or_else(|e| e.into_inner()).get(&start).copied()
}

/// The floor of the texture at `start` is `floor` now (0: none): the copies made after this one keep it.
#[cfg(windows)]
pub(crate) fn note_floor(start: u64, floor: u32) {
    let mut floors = FLOORS.lock().unwrap_or_else(|e| e.into_inner());
    if floor == 0 {
        floors.remove(&start);
    } else {
        floors.insert(start, floor);
    }
}

/// Whether a host copy of a texture of description `desc` can be made level by level with a floor: the shape
/// `hosted` makes so (a two-dimensional texture of one layer and several levels, filled by the title, one the
/// upload can read).
#[cfg(windows)]
fn floorable(desc: &ResourceDesc) -> bool {
    const TEXTURE_2D: u32 = 3;
    fills(desc)
        && desc.dimension == TEXTURE_2D
        && desc.depth_or_array_size == 1
        && desc.mip_levels > 1
        && desc.sample_count <= 1
        && texture_layout(desc).is_some_and(|t| detilable(&t.planes[0].layout))
}

/// The bytes of title memory the levels below `level` of the placed texture at `start` take, if it can have a
/// floor ([`floorable`]): what a floor of `level` gives back of a copy that is whole.
#[cfg(windows)]
pub(crate) fn bytes_below_level(start: u64, level: u32) -> Option<u64> {
    let (this, _) = *placed_here(start).first()?;
    let r = resource(this as This);
    if !floorable(&r.desc) {
        return None;
    }
    let layout = texture_layout(&r.desc)?;
    let l = &layout.planes[0].layout;
    Some(l.size.saturating_sub(l.bytes_from(level)))
}

/// Whether the host copy of the placed texture at `start` is made level by level (`Some(true)`), whole
/// (`Some(false)`), or not made (`None`), without counting as a use of it.
#[cfg(windows)]
pub(crate) fn copy_is_tiled(start: u64) -> Option<bool> {
    placed_here(start).into_iter().find_map(|(this, _)| {
        let made = resource(this as This).host.made.lock().unwrap_or_else(|e| e.into_inner());
        made.as_ref().map(|(host, _)| host.tiled.is_some())
    })
}

/// The host copy of the placed texture at `start` is whole, and the shaders were seen not to sample it above level
/// `floor` (`crate::lodfeed`): it is taken out, as the compaction does ([`remake_for_compaction`]: the slots go on
/// showing it until the next is filled), and the next copy is made level by level and starts at the floor
/// ([`FLOORS`]). Returns the bytes of the copies taken; 0 if none was (not floorable, not whole, written by the
/// host), and then nothing is asked of the next copy.
#[cfg(windows)]
pub(crate) fn remake_with_floor(start: u64, floor: u32) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let mut bytes = 0u64;
    let mut taken = Vec::new();
    for (this, _) in placed_here(start) {
        let r = resource(this as This);
        if !floorable(&r.desc) {
            continue;
        }
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let whole = made.as_ref().is_some_and(|(host, _)| host.tiled.is_none() && host.filled);
        if !whole || crate::texture::host_wrote(this) || alias_of(this as This).is_some() {
            continue;
        }
        // Under the lock, as in `let_go_idle` and `remake_for_compaction`.
        crate::texture::unstage(this as This);
        let Some(old) = made.take() else { continue };
        r.host.wanted.store(u32::MAX, Relaxed);
        r.host.grown.store(true, Relaxed);
        bytes += old.0.bytes;
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        taken.push((r.data() as usize, footprint(&r.desc).map_or(0, |f| f.size) as usize));
    }
    if bytes > 0 {
        note_floor(start, floor);
        for (at, len) in taken {
            // The slots at its memory are due from the next frame, as when the runtime maps memory under them.
            crate::descriptor::host::remapped(at, len);
        }
    }
    bytes
}

/// `VICTORY_TEXTURE_DEAD_SWEEP=1` (off by default; `VICTORY_VRAM_LEAN=1` turns it on): the sweep of
/// [`sweep_dead`] runs.
#[cfg(windows)]
pub(crate) fn dead_sweep_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        match std::env::var("VICTORY_TEXTURE_DEAD_SWEEP").ok().as_deref().map(str::trim) {
            Some("1") => true,
            Some("0") => false,
            _ => std::env::var("VICTORY_VRAM_LEAN").is_ok_and(|v| v.trim() == "1"),
        }
    })
}

/// What [`sweep_dead`] needs to know of a texture to say that its host copy is dead weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeadFacts {
    /// The title places it in memory and fills it ([`fills`]), and the host never copied into it.
    pub(crate) refilled: bool,
    /// The first page of its title memory is committed.
    pub(crate) mapped: bool,
    /// The host copy's reference counts: the `Arc` of the texture and the COM count of the card's texture. One each
    /// when only the title texture holds it: no list recorded and not yet reset names it, no descriptor slot shows
    /// it.
    pub(crate) holders: (usize, u32),
    /// Not asked for lately (a thread that asked and has not yet recorded its use is protected by that alone).
    pub(crate) idle: bool,
}

/// What the dead sweep does with a texture it looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dead {
    /// Not dead (or held): leaves it, and forgets that it was found unmapped.
    Alive,
    /// Unmapped and free to go, for the first time (or not for [`DEAD_GRACE_MS`] yet): notes the moment.
    Noted,
    /// Unmapped for [`DEAD_GRACE_MS`] and held by nothing: its host copy goes.
    Free,
}

/// How long a texture's title memory stays unmapped before its host copy is let go: a title that moves a texture
/// in its streaming memory unmaps it before it maps it again ([`crate::tiles`] has the same grace for tiles).
pub(crate) const DEAD_GRACE_MS: u64 = 5000;

/// The textures looked at in one call of [`sweep_dead`]: the walk over all of a play's textures (16,000 with a host
/// copy and more without) is spread over calls, once a second each.
pub(crate) const DEAD_SLICE: usize = 1024;

/// The rule of the dead sweep, pure. `first`: the moment (ms) the texture was first found unmapped and free, if it
/// was. A host copy that anything still holds is never let go (a list that names it would draw from a freed
/// texture): the answer is [`Dead::Alive`] whatever the memory says, and the moment is forgotten.
pub(crate) fn dead_step(f: &DeadFacts, first: Option<u64>, now: u64) -> Dead {
    if !f.refilled || f.mapped || f.holders != (1, 1) || !f.idle {
        return Dead::Alive;
    }
    match first {
        Some(at) if now.saturating_sub(at) >= DEAD_GRACE_MS => Dead::Free,
        _ => Dead::Noted,
    }
}

/// Since the start: host copies of placed textures the dead sweep let go, their bytes (levels' tiles included), and
/// the textures found unmapped and held by a slot or a list.
#[cfg(windows)]
pub(crate) static DEAD_SWEPT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Once a second after [`let_go_idle`] (`VICTORY_TEXTURE_DEAD_SWEEP=1`): lets go the host copies of placed textures
/// whose title memory is not mapped any more (the title streamed them out or released the memory; 182 MB of 16,000
/// copies in the fluid mode's run, VRAM3 cut 4b). [`let_go_idle`] keeps a copy for ten minutes while the card is
/// under 88 % of its budget, and then lets go the longest idle first; these are the ones that cannot be shown
/// again before the title maps their memory (the next use makes a copy anew and uploads it from title memory,
/// the page check of the upload and the `remapped` notice of the runtime see to it).
///
/// A copy goes when [`dead_step`] says so: the first page of its memory unmapped at two looks [`DEAD_GRACE_MS`]
/// apart, the copy filled from title memory (the host never copied into it), idle, and held by the title texture
/// alone (no list, no slot). Incremental: [`DEAD_SLICE`] textures each time, in address order, the next ones at the
/// next call; a page query costs a few microseconds, so a call takes some milliseconds at most.
#[cfg(windows)]
pub(crate) fn sweep_dead() {
    if dead_sweep_on() {
        dead_round(crate::host::now_ms(), &|_, used| crate::host::long_ago(used, 2000, 4));
    }
}

/// One call of [`sweep_dead`] at the moment `now` (ms): `idle(texture, used)` says whether the texture, its host
/// copy last asked for at `used` (`crate::host::moment`), has been left alone long enough.
#[cfg(windows)]
fn dead_round(now: u64, idle: &dyn Fn(usize, u64) -> bool) {
    use std::sync::atomic::Ordering::Relaxed;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    // Textures found unmapped, and when first.
    static FOUND: std::sync::Mutex<std::collections::BTreeMap<usize, u64>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    let began = std::time::Instant::now();
    let (mut went, mut bytes, mut held, mut looked) = (0u64, 0u64, 0u64, 0usize);
    // The table is held for the walk, as in `let_go_idle`: a texture leaves it before it is freed.
    let all = textures();
    let from = FROM.load(Relaxed);
    let mut last = None;
    for &at in all.range(from..).take(DEAD_SLICE) {
        looked += 1;
        last = Some(at);
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.placed.load(Relaxed) || !fills(&r.desc) || r.host.used.load(Relaxed) == 0 {
            continue;
        }
        let first = FOUND.lock().unwrap_or_else(|e| e.into_inner()).get(&at).copied();
        if crate::texture::committed(r.data().cast_const(), 1) {
            if first.is_some() {
                FOUND.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
            }
            continue;
        }
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.is_none() {
            drop(made);
            FOUND.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
            continue;
        }
        let facts = {
            let Some((host, _)) = made.as_ref() else { continue };
            DeadFacts {
                refilled: host.filled && !crate::texture::host_wrote(at),
                mapped: false,
                holders: (std::sync::Arc::strong_count(host), crate::host::references(&host.texture)),
                idle: idle(at, r.host.used.load(Relaxed)),
            }
        };
        let verdict = dead_step(&facts, first, now);
        let gone = if verdict == Dead::Free {
            // Under the lock: the next use must not find the staging state of the texture let go.
            crate::texture::unstage(at as This);
            r.host.wanted.store(u32::MAX, Relaxed);
            made.take()
        } else {
            None
        };
        drop(made);
        match (verdict, gone) {
            (Dead::Free, Some((host, _))) => {
                FOUND.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                went += 1;
                bytes += host.bytes + host.tiled.as_ref().map_or(0, |t| t.given_bytes());
                crate::host::retire(host);
            }
            (Dead::Noted, _) => {
                FOUND.lock().unwrap_or_else(|e| e.into_inner()).entry(at).or_insert(now);
            }
            _ => {
                // Unmapped but held, in use or not ours to remake: looked at again later.
                FOUND.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
                held += u64::from(!facts.refilled || facts.holders != (1, 1));
            }
        }
    }
    FROM.store(if looked < DEAD_SLICE { 0 } else { last.map_or(0, |at| at + 1) }, Relaxed);
    if looked < DEAD_SLICE {
        // End of a round: textures gone from the table leave the notes too.
        FOUND.lock().unwrap_or_else(|e| e.into_inner()).retain(|at, _| all.contains(at));
    }
    drop(all);
    DEAD_SWEPT[2].fetch_add(held, Relaxed);
    if went > 0 {
        DEAD_SWEPT[0].fetch_add(went, Relaxed);
        DEAD_SWEPT[1].fetch_add(bytes, Relaxed);
        crate::host::trail(|| {
            format!(
                "dead sweep: {went} host copies of placed textures whose title memory is not mapped let go ({} KiB), in {} us",
                bytes >> 10,
                began.elapsed().as_micros()
            )
        });
    }
}

/// Once a second, after [`let_go_idle`] (`VICTORY_POOL_COMPACT=1`): makes
/// again the host copies that lie in the blocks of textures being emptied
/// ([`crate::pool::compact_step`]), up to [`crate::pool::compact_bytes`] a
/// call. Each is taken out of its title texture as [`want_level`] does for a
/// copy that is replaced (the slots that show it go on showing it, the host
/// copy is held for the threads that may be about to record its use), its
/// staging state goes, and the slots at its memory are made due: the next
/// use makes the copy anew (in a block that stays, with
/// `VICTORY_POOL_FIT`), the upload fills it from title memory, and the slots
/// show it once that has run ([`crate::descriptor::host::levels_changed_after`]).
/// What the title's CPU never wrote is all that is moved: a copy the host
/// wrote (its contents are on the card alone), one that stands for another
/// texture's memory ([`alias_of`]), one made level by level, and one that
/// was not made in a block is left where it is.
///
/// The block is empty once every one of its textures has been made again
/// and let go of by its slots (a second and a half later); one that stays
/// is given up after a minute.
#[cfg(windows)]
pub(crate) fn compact_pool() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(victims) = crate::pool::compact_step(crate::host::now_ms()) else {
        return;
    };
    // (`VICTORY_VRAM_RELIEF`: three times the bytes a second while the card is pressed.)
    let mut left = crate::relief::boosted(crate::pool::compact_bytes());
    let (mut moved, mut bytes) = (0u64, 0u64);
    let all = textures();
    for &at in all.iter() {
        if left == 0 {
            break;
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let Some(size) = remake_for_compaction(at, r, &victims) else {
            continue;
        };
        left = left.saturating_sub(size.max(1));
        moved += 1;
        bytes += size;
        // The slots at its memory are due from the next frame, as when the
        // runtime maps memory under them.
        crate::descriptor::host::remapped(r.data() as usize, footprint(&r.desc).map_or(0, |f| f.size) as usize);
    }
    drop(all);
    if moved > 0 {
        crate::pool::COMPACTED[1].fetch_add(moved, Relaxed);
        crate::pool::COMPACTED[4].fetch_add(bytes, Relaxed);
        crate::host::trail(|| format!("pool compaction: {moved} host copies of textures ({} KiB) made again out of blocks being emptied", bytes >> 10));
    }
}

/// The first level the next host copy of a texture is asked for after
/// [`compact_pool`] took its copy, whose levels began at `base`
/// (`VICTORY_HELD_LEVELS`, [`HostTexture::base`]): the one that replaces
/// it must hold every level the old one held, so the slots that wait for it
/// show what they showed. It was `u32::MAX` (whatever views ask for when
/// the copy is made): with no view at the texture's memory at that moment
/// the base was 0 (a whole texture, more than was needed), and with only a
/// view of a later level than the old copy held, a base above the old one,
/// which cut the larger levels off until a view asked for them (the next
/// [`want_level`]). The base [`base_level`] gives for this level is never
/// above `base`. TEXRES1.
#[cfg(any(windows, test))]
fn level_after_compaction(base: u32) -> u32 {
    base
}

/// [`compact_pool`] for one texture: takes the host copy of `at` (`r`) if it
/// lies in one of the blocks being emptied (`victims`) and holds only what
/// title memory holds, and leaves the texture ready to be made again whole
/// and filled from title memory (its staging state gone, the upload that
/// fills the new copy not skipped as `unchanged`). Returns the bytes of the
/// copy taken. The copy is held in [`REPLACED`], for the threads that may
/// be about to record its use and the slots that show it.
#[cfg(windows)]
fn remake_for_compaction(at: usize, r: &Resource, victims: &std::collections::BTreeSet<usize>) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    if !fills(&r.desc) {
        return None;
    }
    let mut made = r.host.made.try_lock().ok()?;
    let hit = made.as_ref().is_some_and(|(host, _)| {
        host.tiled.is_none() && host.filled && victims.contains(&(host.texture.as_raw() as usize))
    });
    if !hit {
        // (A texture in a block being emptied that the title does not fill is one that stays: a render target or the
        // like cut from the block. `VICTORY_TRIM_PIN`: its block is let be.)
        if crate::host::trim::pin()
            && let Some((host, _)) = made.as_ref()
            && host.tiled.is_none()
            && !host.filled
            && victims.contains(&(host.texture.as_raw() as usize))
        {
            crate::pool::pin_owner(host.texture.as_raw() as usize, 2);
        }
        return None;
    }
    let raw = made.as_ref().map(|(host, _)| host.texture.as_raw() as usize)?;
    let wrote = crate::texture::host_wrote(at);
    let aliased = alias_of(at as This).is_some();
    if wrote || aliased {
        // The host copied into it or it shares memory with another: the title's memory is not all of what it is, so
        // it cannot be made again from there, however often the block is tried.
        if crate::host::trim::pin() {
            crate::pool::pin_owner(raw, usize::from(!wrote));
        }
        return None;
    }
    // Under the lock, as in `want_level` and `let_go_idle`.
    crate::texture::unstage(at as This);
    let old = made.take()?;
    r.host.wanted.store(level_after_compaction(old.0.base), Relaxed);
    r.host.grown.store(true, Relaxed);
    let size = old.0.bytes;
    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    Some(size)
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

/// Host textures alive that took memory of their own, by what they are, as
/// a count and the bytes the host gives them: render targets, depth,
/// unordered access (the colour twins of depth among them), the rest
/// (textures the title fills, whether they lie in a block or not).
#[cfg(windows)]
static ALIVE_KINDS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`ALIVE_KINDS`] as (count, bytes) pairs.
#[cfg(windows)]
pub(crate) fn alive_kinds() -> [(u64, u64); 4] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| (ALIVE_KINDS[2 * i].load(Relaxed), ALIVE_KINDS[2 * i + 1].load(Relaxed)))
}

/// What [`target_overlay_census`] found (VRAM3).
#[cfg(windows)]
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct TargetOverlay {
    /// Host copies of render targets, depth and unordered access textures that have memory of their own, and their bytes.
    pub(crate) count: u64,
    pub(crate) bytes: u64,
    /// Of them, those whose title memory overlaps another one's, and their bytes.
    pub(crate) overlapping: u64,
    pub(crate) overlap_bytes: u64,
    /// What one allocation for each cluster of overlapping ones (the biggest of it) would give back.
    pub(crate) shareable_bytes: u64,
    /// Not asked for by anything for 10, 30 and 60 seconds: how many and their bytes.
    pub(crate) idle: [(u64, u64); 3],
    /// VRAMCUT1: the same textures by shape, biggest bytes first (see [`TargetShape`]).
    pub(crate) shapes: Vec<TargetShape>,
    /// VRAMCUT1: the same textures by pixels of one array slice: (count, bytes) of those with at least 3.5 M pixels (2560x1440 and
    /// up), 2 M (1920x1080), 1.5 M (1706x960), 0.9 M (1280x720), 0.2 M, and fewer. MSAA ones (samples above one): (count, bytes).
    pub(crate) by_pixels: [(u64, u64); 6],
    pub(crate) msaa: (u64, u64),
}

/// One shape of target, depth or unordered access texture with memory of its own (VRAMCUT1, `VICTORY_VRAM_TARGETS=1`).
#[cfg(any(windows, test))]
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct TargetShape {
    /// `'T'` a render target, `'D'` depth, `'U'` unordered access only.
    pub(crate) kind: char,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) array: u16,
    pub(crate) mips: u16,
    pub(crate) format: u32,
    pub(crate) samples: u32,
    pub(crate) count: u64,
    pub(crate) bytes: u64,
    /// Not asked for by anything for 30 seconds: how many and their bytes.
    pub(crate) idle30: (u64, u64),
}

/// Which row of [`TargetOverlay::by_pixels`] a texture of `pixels` (one slice of it) goes in.
#[cfg(any(windows, test))]
fn pixel_class(pixels: u64) -> usize {
    const EDGES: [u64; 5] = [3_500_000, 2_000_000, 1_500_000, 900_000, 200_000];
    EDGES.iter().position(|&e| pixels >= e).unwrap_or(EDGES.len())
}

/// Adds one texture to the shapes: the same `key` is the same row.
#[cfg(any(windows, test))]
fn add_shape(shapes: &mut Vec<TargetShape>, key: TargetShape, bytes: u64, idle30: bool) {
    let row = match shapes.iter().position(|s| {
        (s.kind, s.width, s.height, s.array, s.mips, s.format, s.samples)
            == (key.kind, key.width, key.height, key.array, key.mips, key.format, key.samples)
    }) {
        Some(i) => i,
        None => {
            shapes.push(key);
            shapes.len() - 1
        }
    };
    let s = &mut shapes[row];
    s.count += 1;
    s.bytes += bytes;
    if idle30 {
        s.idle30.0 += 1;
        s.idle30.1 += bytes;
    }
}

/// Groups the extents `(start, end, bytes)` into clusters of overlapping ones (an overlap under `slack` bytes does not
/// count: host sizes are rounded up) and gives the count and bytes of those in a cluster of two or more, and what
/// the clusters would give back if each shared the allocation of its biggest member.
#[cfg(any(windows, test))]
fn overlap_clusters(rows: &mut [(u64, u64, u64)], slack: u64) -> (u64, u64, u64) {
    rows.sort_unstable();
    let mut out = (0u64, 0u64, 0u64);
    let mut add = |count: u64, sum: u64, biggest: u64| {
        if count >= 2 {
            out.0 += count;
            out.1 += sum;
            out.2 += sum - biggest;
        }
    };
    let (mut count, mut sum, mut biggest, mut end) = (0u64, 0u64, 0u64, 0u64);
    for &(start, to, size) in rows.iter() {
        if count > 0 && start + slack < end {
            count += 1;
            sum += size;
            biggest = biggest.max(size);
            end = end.max(to);
        } else {
            add(count, sum, biggest);
            (count, sum, biggest, end) = (1, size, size, to);
        }
    }
    add(count, sum, biggest);
    out
}

/// Diagnostics for the census (`VICTORY_VRAM_TARGETS=1`; walks every title texture, a few milliseconds): the host copies
/// of targets, depth and unordered access textures, how many of them lie where another one's title memory does (the
/// title overlays such textures on the console, in time; we give each its own committed memory) and how long they have
/// gone unused (a target of a scene left behind keeps its memory: only the textures the title fills are let go idle).
#[cfg(windows)]
pub(crate) fn target_overlay_census() -> TargetOverlay {
    use std::sync::atomic::Ordering::Relaxed;
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    let mut out = TargetOverlay::default();
    let mut rows: Vec<(u64, u64, u64)> = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        if r.desc.dimension == BUFFER || r.desc.flags & TARGET_DEPTH_UNORDERED == 0 {
            continue;
        }
        let bytes = match r.host.made.try_lock() {
            Ok(made) => made.as_ref().map_or(0, |(host, _)| host.bytes),
            Err(_) => 0,
        };
        if bytes == 0 {
            continue;
        }
        out.count += 1;
        out.bytes += bytes;
        let start = r.data() as u64;
        rows.push((start, start + bytes, bytes));
        let used = r.host.used.load(Relaxed);
        let class = &mut out.by_pixels[pixel_class(r.desc.width * u64::from(r.desc.height))];
        class.0 += 1;
        class.1 += bytes;
        if r.desc.sample_count > 1 {
            out.msaa.0 += 1;
            out.msaa.1 += bytes;
        }
        let key = TargetShape {
            kind: if r.desc.flags & 0x2 != 0 {
                'D'
            } else if r.desc.flags & 0x1 != 0 {
                'T'
            } else {
                'U'
            },
            width: r.desc.width,
            height: r.desc.height,
            array: r.desc.depth_or_array_size,
            mips: r.desc.mip_levels,
            format: r.desc.format,
            samples: r.desc.sample_count,
            ..TargetShape::default()
        };
        add_shape(&mut out.shapes, key, bytes, used != 0 && crate::host::long_ago(used, 30_000, 0));
        for (i, ms) in [10_000u64, 30_000, 60_000].into_iter().enumerate() {
            if used != 0 && crate::host::long_ago(used, ms, 0) {
                out.idle[i].0 += 1;
                out.idle[i].1 += bytes;
            }
        }
    }
    drop(all);
    (out.overlapping, out.overlap_bytes, out.shareable_bytes) = overlap_clusters(&mut rows, 64 << 10);
    out.shapes.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    out
}

/// Which of [`ALIVE_KINDS`] a texture with these host flags is.
#[cfg(any(windows, test))]
fn kind_of(flags: u32) -> usize {
    const TARGET: u32 = 0x1;
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    if flags & DEPTH != 0 {
        1
    } else if flags & TARGET != 0 {
        0
    } else if flags & UNORDERED != 0 {
        2
    } else {
        3
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let kind = kind_of(flags);
        ALIVE_KINDS[2 * kind].fetch_add(1, Relaxed);
        ALIVE_KINDS[2 * kind + 1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            levels: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            pending: None,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            levels: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            pending: None,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.tiled.is_none() {
            let kind = kind_of(self.flags);
            ALIVE_KINDS[2 * kind].fetch_sub(1, Relaxed);
            ALIVE_KINDS[2 * kind + 1].fetch_sub(self.bytes, Relaxed);
        }
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Option<crate::host::Ticket>)> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Option<crate::host::Ticket>)> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    // (Not a reserved one: a texture cut from a block has memory of its own
    // and no tiles for `crate::tiles` to give. Before this the pool took
    // every one of them, `Tiled::make` found nothing to cut, and levels on
    // demand never made a single texture.)
    if !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| detilable(&t.planes[0].layout))
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some((t, None));
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    let mut ticket = None;
    if !reserved && made.is_ok() && let Some(t) = &texture {
        // Asked for without waiting for the system (`VICTORY_TEX_RESIDENT_ASYNC`: the texture is shown to no slot
        // until the answer is in), or made resident and mapped here, as it always was.
        let ready = match crate::host::resident_texture(&host.device, t) {
            Ok(Some(asked)) => {
                ticket = Some(asked);
                Ok(())
            }
            Ok(None) => crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device)),
            Err(e) => Err(e),
        };
        if let Err(e) = ready {
            tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
            texture = None;
        }
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
        // Render targets and depth are written and read by every frame; the other textures made whole
        // are read by it (`VICTORY_VRAM_HOLD`; a reserved texture's memory is the heaps of tiles').
        if !reserved {
            let class = if d.flags & (TARGET | DEPTH) != 0 {
                crate::vram::Class::Max
            } else {
                crate::vram::Class::High
            };
            crate::vram::prioritize_resource(&host.device, t, class);
        }
    }
    texture.map(|t| (t, ticket))
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded_levels`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only up to the size the card's room allows
    /// ([`level_cap_for`]).
    /// Returns, if a level is still without its tiles, the cap it was
    /// uploaded under: the caller records the upload again later, when
    /// [`may_retry`] says the card takes more.
    /// With the levels `untouched` (held by the title, with tiles, their bytes as the card has them:
    /// `VICTORY_UPLOAD_LEVELS`) left as they are by an upload that writes the levels `held`.
    pub(crate) fn uploaded_levels(&self, held: u32, untouched: u32, memory: u64, bake: bool) -> Option<u64> {
        let tiled = self.0.tiled.as_ref()?;
        // An upload recorded for a decoration bake's pass gives its levels
        // by the bake's line (RED1), wherever this step runs.
        let _room = bake.then(bake_room);
        let video = crate::host::host().and_then(|h| h.video_memory());
        let (mut cap, hot) = hot_level_cap(video);
        // A texture draws read through a table is given levels as if the
        // card had more room (`crate::priority`).
        if hot > cap && crate::priority::enabled() && tiled.heat() == crate::priority::Heat::Hot {
            cap = hot;
            crate::tiles::STATS[16].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // A texture on screen is given more, within the ceiling and the ledger (`crate::roomprio`).
        let (extra, room) = if crate::roomprio::acting() && tiled.onscreen(crate::roomprio::onscreen_ms()) {
            prio_state(video, cap)
        } else {
            (cap, 0)
        };
        // (TILE1: levels the cap of `crate::tilecap` left for later wait for it to let go: `for_retry`.)
        crate::tilecap::take_deferred();
        let (changed, waiting) = tiled.uploaded_levels_prio(&self.0.texture, held, untouched, cap, extra, room);
        let deferred = crate::tilecap::take_deferred() != 0;
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting.then(|| crate::tilecap::waiting_cap(cap.max(extra), deferred))
    }

    /// The texture has had an upload: [`crate::tiles::pass`] looks at it
    /// from now on; `memory` as above.
    pub(crate) fn track(&self, memory: u64) {
        crate::tiles::track(memory, &self.0);
    }

    /// Its handle for the list of textures waiting for levels
    /// ([`crate::descriptor::host::levels_waiting`]).
    pub(crate) fn weak(&self) -> std::sync::Weak<HostTexture> {
        std::sync::Arc::downgrade(&self.0)
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
        },
    });
    // Volumes the title makes (light, fog and grading tables): their size is a
    // quality choice it makes per run (IMG1: 64x64x32 against 64x64x64), so
    // when it chose is logged beside what the host showed it by then.
    #[cfg(windows)]
    if desc.dimension == 4 && desc.depth_or_array_size >= 16 {
        tracing::info!(
            width = desc.width,
            height = desc.height,
            depth = desc.depth_or_array_size,
            format = desc.format,
            flags = desc.flags,
            frame = crate::frame::current(),
            at_ms = crate::host::now_ms(),
            "the title makes a volume texture"
        );
    }
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        // A default heap (or a custom one without CPU pages): no CPU of the
        // title writes the buffer, only shaders and our own copies.
        let gpu_only = heap.kind == 1 || (heap.kind == 4 && heap.cpu_pages == 1);
        crate::shadow::register(at, resource.data() as u64, desc.width, gpu_only);
        // An upload heap and no unordered access: the title's CPU writes it and no shader can
        // (`VICTORY_ZEROCOPY=2`: the GPU reads the title's own bytes).
        const UNORDERED_ACCESS: u32 = 4;
        if heap.kind == 2 && desc.flags & UNORDERED_ACCESS == 0 {
            crate::shadow::mark_cpu_written(at, resource.data() as u64);
        }
        // The big ones are named with how they were made: heap type, CPU page
        // property, pool, flags (what the title could write from the CPU).
        if desc.width >= 16 << 20 {
            tracing::info!(
                at = format_args!("{:#x}", resource.data() as u64),
                bytes = desc.width,
                heap_kind = heap.kind,
                cpu_pages = heap.cpu_pages,
                pool = heap.pool,
                heap_flags,
                desc = ?desc,
                committed = matches!(resource.backing, Backing::Committed(_)),
                "a big title buffer"
            );
        }
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: crate::lockstat::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    crate::lockstat::Mutex::new(crate::lockstat::id::PLACED, std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`].
#[cfg(windows)]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(windows)]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(windows)]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing and the readiness notes, which must not count as a use).
#[cfg(windows)]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    let _time = crate::opcost::time(crate::opcost::Op::PlacedAt);
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // What this thread was answered for the same ask: the map's answers are made once and kept for the run, so the
    // lock is not taken for them again (`VICTORY_PLACED_CACHE`).
    let remembered = crate::placedcache::on();
    if remembered && let Some(r) = crate::placedcache::get(address, desc) {
        return Some(r as This);
    }
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    if crate::claims::aside() {
        // The table is locked for the look and for the put, not for the making of the resource (a texture of the
        // card's memory: every other draw's texture waited for it), and the count of the filler's twins is kept
        // by a table of this thread's before the one of all.
        if raw != key {
            thread_local! {
                static SEEN: std::cell::RefCell<std::collections::HashSet<(u64, [u32; 14])>> = Default::default();
            }
            let new = SEEN.with(|seen| {
                let mut seen = seen.borrow_mut();
                if seen.len() >= 8192 {
                    seen.clear();
                }
                seen.insert((address, raw))
            });
            if new {
                note_filler_twin(address, &raw, &key);
            }
        }
        let by = (address, desc.iter().fold(0u64, |h, &w| (h.rotate_left(9) ^ u64::from(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        loop {
            let found = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)).copied();
            if let Some(r) = found {
                if remembered {
                    crate::placedcache::put(address, &raw, r);
                }
                return Some(r as This);
            }
            let Some(_claim) = PLACED_MAKING.claim(by, || {}) else {
                continue;
            };
            let found = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)).copied();
            if let Some(r) = found {
                if remembered {
                    crate::placedcache::put(address, &raw, r);
                }
                return Some(r as This);
            }
            let out = make_placed(address, desc)?;
            PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).insert((address, *desc), out as usize);
            if remembered {
                crate::placedcache::put(address, &raw, out as usize);
            }
            return Some(out);
        }
    }
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    if raw != key {
        note_filler_twin(address, &raw, &key);
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        if remembered {
            crate::placedcache::put(address, &raw, r);
        }
        return Some(r as This);
    }
    let out = make_placed(address, desc)?;
    map.insert((address, *desc), out as usize);
    if remembered {
        crate::placedcache::put(address, &raw, out as usize);
    }
    Some(out)
}

/// The placed textures being made ([`texture_at`], `VICTORY_LOCK_ASIDE`).
#[cfg(windows)]
static PLACED_MAKING: crate::claims::Claims = crate::claims::Claims::new();

#[cfg(windows)]
/// Counts a texture seen with a filler the key leaves out, if another with the same key and the same address was
/// seen with another ([`PLACED_TWINS`]).
fn note_filler_twin(address: u64, raw: &[u32; 14], key: &[u32; 14]) {
    let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
    if seen.insert((address, *raw)) {
        let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
            let mut blank = *r;
            blank[1] = 0;
            blank[13] = 0;
            blank == *key
        });
        if others.count() > 1 {
            PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(windows)]
/// The resource of a texture placed at `address` with the description `desc` (the key), made and not put in
/// [`PLACED_TEXTURES`].
fn make_placed(address: u64, desc: &[u32; 14]) -> Option<This> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Targets whose title memory overlaps are clustered; one allocation for a cluster is the biggest member's.
    #[test]
    fn overlapping_targets_form_clusters_whose_sharing_gives_back_all_but_the_biggest() {
        const MB: u64 = 1 << 20;
        // Three overlay one range (8 MB, 4 MB at its start, 2 MB inside), one lies alone, two touch only by a rounded size.
        let mut rows = vec![
            (100 * MB, 108 * MB, 8 * MB),
            (100 * MB, 104 * MB, 4 * MB),
            (105 * MB, 107 * MB, 2 * MB),
            (200 * MB, 203 * MB, 3 * MB),
            (300 * MB, 304 * MB + 4096, 4 * MB),
            (304 * MB, 308 * MB, 4 * MB),
        ];
        let (members, bytes, shareable) = overlap_clusters(&mut rows, 64 << 10);
        assert_eq!((members, bytes, shareable), (3, 14 * MB, 6 * MB));
        // Without the slack the two that touch by rounding count as one cluster too.
        let (members, bytes, shareable) = overlap_clusters(&mut rows, 0);
        assert_eq!((members, bytes, shareable), (5, 22 * MB, 10 * MB));
        assert_eq!(overlap_clusters(&mut [], 0), (0, 0, 0));
        assert_eq!(overlap_clusters(&mut [(1, 5, 4)], 0), (0, 0, 0));
    }

    /// Host textures are told apart for the census by their flags: depth before target before unordered access.
    #[test]
    fn host_textures_are_counted_by_what_they_are_for_the_census() {
        assert_eq!(kind_of(0x1), 0);
        assert_eq!(kind_of(0x2), 1);
        assert_eq!(kind_of(0x3), 1, "a depth texture is not a target");
        assert_eq!(kind_of(0x4), 2);
        assert_eq!(kind_of(0x5), 0, "a target that shaders write is a target");
        assert_eq!(kind_of(0x8), 3, "denying shader access makes it no other kind");
        assert_eq!(kind_of(0), 3);
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    /// `VICTORY_XOR_READBACK=0` (and only `0`) leaves the XOR modes out of the read-back, as `VICTORY_XOR_UPLOAD=0`
    /// leaves them out of the uploads; the modes without XOR are landed either way.
    #[test]
    fn the_xor_readback_switch_leaves_out_the_xor_modes_only() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = |swizzle| {
            Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle,
            })
            .expect("a layout")
        };
        assert!(xor_readback_from(None));
        assert!(xor_readback_from(Some("1")));
        assert!(!xor_readback_from(Some("0")));
        let (plain, xor) = (layout(Swizzle::SW_64KB_S), layout(Swizzle::SW_64KB_S_X));
        assert!(!plain.desc.swizzle.xor() && xor.desc.swizzle.xor());
        for (on, plain_lands, xor_lands) in [(true, true, true), (false, true, false)] {
            assert_eq!(lands_back(&plain, on), plain_lands);
            assert_eq!(lands_back(&xor, on), xor_lands);
        }
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    #[test]
    fn a_bake_pass_has_the_line_of_a_card_without_the_fluid_mode() {
        // RED1: the fluid mode's 80 stays the line of every other pass; the bake's is 97 (or none: 0).
        assert_eq!(room_share(80, 0, false, 0), 80);
        assert_eq!(room_share(80, 0, false, 97), 97);
        // The backlog's share (ROOM_ENTRY_PERCENT) stays while it is above the bake's.
        assert_eq!(room_share(80, 90, true, 0), 90);
        assert_eq!(room_share(80, 90, false, 0), 80);
        assert_eq!(room_share(80, 90, true, 97), 97);
        // A line above the bake's is never lowered by it.
        assert_eq!(room_share(97, 0, false, 90), 97);
    }

    #[cfg(windows)]
    #[test]
    fn the_bake_line_holds_only_under_its_guard_and_nests() {
        assert!(!in_bake_room());
        {
            let _outer = bake_room();
            assert!(in_bake_room());
            {
                let _inner = bake_room();
                assert!(in_bake_room());
            }
            assert!(in_bake_room(), "the inner guard puts back what it found");
        }
        assert!(!in_bake_room());
        // Another thread is not under it.
        let _guard = bake_room();
        assert!(!std::thread::spawn(in_bake_room).join().unwrap());
    }

    #[test]
    fn level_cap_falls_as_the_card_runs_out_of_room() {
        const MB: i64 = 1 << 20;
        // Plenty of room, or nothing that limits: any size.
        assert_eq!(level_cap_for(i64::MAX), u64::MAX);
        assert_eq!(level_cap_for(1536 * MB), u64::MAX);
        // Each step down of the headroom takes the next size away.
        let caps: Vec<u64> =
            [1535, 1024, 1023, 512, 511, 256, 255, 1, 0, -128, -129].map(|mb| level_cap_for(mb * MB)).to_vec();
        assert_eq!(
            caps,
            [16 << 20, 16 << 20, 4 << 20, 4 << 20, 1 << 20, 1 << 20, 256 << 10, 256 << 10, 64 << 10, 64 << 10, 64 << 10]
        );
        // TEXRES1: past the line by more than 128 MB a texture still gets the tail of its chain (one tile and the
        // packed levels), until the card stands `TAIL_MB` past it; a card that must stop at 128 MB (the old rule)
        // gives none beyond.
        assert_eq!(level_cap_for(-TAIL_MB * MB), 64 << 10);
        assert_eq!(level_cap_for(-TAIL_MB * MB - 1), 0);
        assert_eq!(level_cap_within(-129 * MB, -128 * MB), 0);
        assert_eq!(level_cap_within(-128 * MB, -128 * MB), 64 << 10);
        assert_eq!(level_cap_within(-500 * MB, -600 * MB), 64 << 10);
        assert_eq!(level_cap_within(-601 * MB, -600 * MB), 0);
        // Never less than the old 128 MB, whatever the floor says.
        assert_eq!(level_cap_within(-100 * MB, 0), 64 << 10);
        // The cap never grows as the card fills.
        let rising: Vec<u64> = (-1100..=1600).step_by(7).map(|mb| level_cap_for(mb * MB)).collect();
        assert!(rising.windows(2).all(|w| w[0] <= w[1]));
        assert!((-1024..0).all(|mb| level_cap_for(mb * MB) > 0), "a texture short of room is never left with no level");
        assert!(caps.windows(2).all(|w| w[0] >= w[1]), "never more memory for a fuller card");
        // Past an explicit limit: none.
        assert_eq!(level_cap_for(i64::MIN), 0);
    }

    #[test]
    fn a_texture_left_short_is_uploaded_again_when_the_cap_grows() {
        const MB: i64 = 1 << 20;
        // Uploaded while the card was past its line (cap 64 KiB), a card
        // that stays past it gives no reason to try again; one that takes
        // 1 MiB levels later does, once, and a second try at that cap
        // does not repeat.
        let at = level_cap_for(-100 * MB);
        assert!(!retry_allowed(level_cap_for(-100 * MB), at, true));
        assert!(!retry_allowed(level_cap_for(-200 * MB), at, true));
        let later = level_cap_for(300 * MB);
        assert!(retry_allowed(later, at, true));
        assert!(!retry_allowed(later, later, true));
        // A texture that got no level at all (cap 0) tries again as soon as any fits.
        assert!(retry_allowed(level_cap_for(-100 * MB), level_cap_for(-2000 * MB), true));
        // The old rule (`VICTORY_LEVELS_RETRY=0`): only with room for any size.
        assert!(!retry_allowed(later, at, false));
        assert!(retry_allowed(u64::MAX, at, false));
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// The compaction takes a copy out of a block being emptied; the one
    /// made in its place holds every level the first did, is not taken for
    /// filled (the upload that fills it from title memory is not skipped as
    /// `unchanged`) and has no staging state of the old one.
    #[cfg(windows)]
    #[test]
    fn a_texture_made_again_by_the_compaction_comes_back_whole_and_unfilled() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        let r = resource(texture);
        let raw = |copy: &HostTexture| copy.texture.as_raw() as usize;
        // A copy of the levels from the third on.
        want_level(texture, 2);
        let first = host_copy(texture).unwrap();
        assert_eq!(first.base, 2);
        // A block not being emptied, or none: nothing is taken.
        let none = std::collections::BTreeSet::new();
        assert_eq!(remake_for_compaction(texture as usize, r, &none), None);
        assert_eq!(host_copy(texture).unwrap().serial, first.serial);
        // In a block being emptied: taken, and the next one holds the same levels.
        let victims = std::collections::BTreeSet::from([raw(&first)]);
        assert_eq!(remake_for_compaction(texture as usize, r, &victims), Some(first.bytes));
        assert!(made_copy(texture).is_none(), "the copy is taken at once");
        assert!(!crate::texture::is_staged(texture), "its staging state goes with it");
        assert_eq!(r.host.wanted.load(Relaxed), 2, "the next copy is asked for from the level the last began at");
        let second = host_copy(texture).unwrap();
        assert!(second.serial != first.serial);
        assert!(second.base <= first.base, "never fewer levels than before: {} against {}", second.base, first.base);
        assert!(second.grown.load(Relaxed));
        assert!(second.holds.lock().unwrap().is_none(), "it is filled from title memory: nothing is held for it yet");
        // SAFETY: live textures.
        let (a, b) = unsafe { (first.texture.GetDesc(), second.texture.GetDesc()) };
        assert_eq!((a.Width, a.Height, a.MipLevels), (b.Width, b.Height, b.MipLevels));
        // A whole copy comes back whole.
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        assert_eq!(more.base, 0);
        let victims = std::collections::BTreeSet::from([raw(&more)]);
        assert_eq!(remake_for_compaction(texture as usize, r, &victims), Some(more.bytes));
        assert_eq!(r.host.wanted.load(Relaxed), 0);
        let again = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { again.texture.GetDesc() };
        assert_eq!((again.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(again.holds.lock().unwrap().is_none());
        // The level the next copy is asked for never lies above the old base.
        for level in [0u32, 2, 8] {
            assert!(base_level(&r.desc, level_after_compaction(level)) <= level);
        }
    }
    fn dead_facts() -> DeadFacts {
        DeadFacts { refilled: true, mapped: false, holders: (1, 1), idle: true }
    }

    #[test]
    fn the_dead_sweep_waits_for_the_grace_and_never_takes_what_anything_holds() {
        let f = dead_facts();
        // First look: noted. A second one before the grace: still noted. After it: let go.
        assert_eq!(dead_step(&f, None, 10_000), Dead::Noted);
        assert_eq!(dead_step(&f, Some(10_000), 10_000 + DEAD_GRACE_MS - 1), Dead::Noted);
        assert_eq!(dead_step(&f, Some(10_000), 10_000 + DEAD_GRACE_MS), Dead::Free);
        // A list that names the copy (a second `Arc`), a slot that shows it (a second reference of the card's
        // texture) or a thread that asked for it a moment ago: never, however long it was unmapped.
        for held in [(2, 1), (1, 2), (3, 4), (0, 1), (1, 0)] {
            let g = DeadFacts { holders: held, ..f };
            assert_eq!(dead_step(&g, Some(0), u64::MAX), Dead::Alive, "holders {held:?}");
        }
        assert_eq!(dead_step(&DeadFacts { idle: false, ..f }, Some(0), u64::MAX), Dead::Alive);
        // Memory mapped again: alive, the note is forgotten by the caller.
        assert_eq!(dead_step(&DeadFacts { mapped: true, ..f }, Some(0), u64::MAX), Dead::Alive);
        // A copy the host wrote into, or one the title does not fill: its contents are on the card alone.
        assert_eq!(dead_step(&DeadFacts { refilled: false, ..f }, Some(0), u64::MAX), Dead::Alive);
        // A clock that went back never lets go early.
        assert_eq!(dead_step(&f, Some(20_000), 10_000), Dead::Noted);
    }

    /// A placed texture whose title memory is decommitted loses its host copy after the grace, if only its title
    /// texture holds the copy; one that a list (a second `Arc`) still names keeps it, and gets it back to be let
    /// go once the list has let go.
    #[cfg(windows)]
    #[test]
    fn the_dead_sweep_lets_go_a_copy_of_unmapped_memory_but_not_one_a_list_holds() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if crate::host::host().is_none() {
            return;
        }
        // The moment of a use is 0 in the first tenth of a second of a process ("never used").
        let _ = crate::host::now_ms();
        std::thread::sleep(std::time::Duration::from_millis(250));
        // 256x256 BC7, nine levels, as the compaction test's.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let texture = texture_at(at as u64, &desc).unwrap();
        let mine = texture as usize;
        let only_mine = move |t: usize, _| t == mine;
        let copy = host_copy(texture).unwrap();
        let list = copy.clone();
        assert!(made_copy(texture).is_some());
        // Mapped: nothing happens, whenever.
        dead_round(0, &only_mine);
        dead_round(1_000_000, &only_mine);
        assert!(made_copy(texture).is_some(), "mapped memory keeps its copy");
        // Unmapped: noted, then (after the grace) not let go while a list holds the copy.
        // SAFETY: the pages are ours.
        assert_ne!(unsafe { VirtualFree(at, whole, MEM_DECOMMIT) }, 0);
        dead_round(2_000_000, &only_mine);
        dead_round(2_000_000 + DEAD_GRACE_MS + 1, &only_mine);
        assert!(made_copy(texture).is_some(), "a list that names the copy keeps it");
        drop(copy);
        dead_round(2_000_000 + 2 * DEAD_GRACE_MS, &only_mine);
        assert!(made_copy(texture).is_some(), "still held by the list's reference");
        drop(list);
        // Nothing holds it: noted anew (the held look forgot the first), then let go after the grace.
        dead_round(3_000_000, &only_mine);
        assert!(made_copy(texture).is_some(), "the grace has not passed since it was found free");
        dead_round(3_000_000 + DEAD_GRACE_MS, &only_mine);
        assert!(made_copy(texture).is_none(), "unmapped, idle and held by nothing: let go");
        assert!(!crate::texture::is_staged(texture), "its staging state goes with it");
        // The texture is made again by its next use.
        assert!(host_copy(texture).is_some());
        dead_round(4_000_000, &only_mine);
        dead_round(4_000_000 + DEAD_GRACE_MS, &only_mine);
        assert!(made_copy(texture).is_none());
    }
    /// A whole host copy is taken out when `crate::lodfeed` asks for a floor, and the next is made level by level
    /// and starts at it; a copy made so is not taken again for another.
    #[cfg(windows)]
    #[test]
    fn a_whole_copy_is_made_again_level_by_level_from_its_floor() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !crate::tiles::wanted() {
            return;
        }
        // 2048x2048 BC7, twelve levels.
        let desc = [3u32, 0, 0, 0, 2048, 0, 2048, 0xC_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let start = at as u64;
        let texture = texture_at(start, &desc).unwrap();
        let first = host_copy(texture).unwrap();
        if first.tiled.is_some() {
            // (Made level by level from the start: the card is short of room in this process.)
            return;
        }
        assert_eq!(copy_is_tiled(start), Some(false));
        let gain = bytes_below_level(start, 2).unwrap();
        assert!(gain > (4 << 20), "levels 0 and 1 of 2048x2048 take 5 MB of BC7: {gain}");
        assert_eq!(bytes_below_level(start, 0), Some(0));
        assert_eq!(remake_with_floor(start, 2), first.bytes);
        assert!(made_copy(texture).is_none(), "the copy is taken at once");
        assert_eq!(floor_wanted(start), Some(2));
        let second = host_copy(texture).unwrap();
        let tiled = second.tiled.as_ref().expect("the next copy is made level by level");
        assert_eq!(tiled.floor(), 2);
        assert_eq!(copy_is_tiled(start), Some(true));
        assert!(second.serial != first.serial);
        assert!(second.grown.load(std::sync::atomic::Ordering::Relaxed), "the slots wait for it");
        // One that is level by level already is left alone.
        assert_eq!(remake_with_floor(start, 3), 0);
        note_floor(start, 0);
        assert_eq!(floor_wanted(start), None);
    }
}

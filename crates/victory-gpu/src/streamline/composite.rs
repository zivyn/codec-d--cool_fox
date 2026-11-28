//! The title's interface composite found by its shape (frame generation's colour without the interface).
//!
//! Where the interface is no plane of the present (Series X), the title draws it itself: one triangle that blends
//! the interface target (the title's 2D canvas, an 8-bit colour texture with alpha, 3840x2160 whatever the output)
//! over the frame's colour in the texture it presents, after the scene's composite into the same texture. The
//! colour without the interface is the presented texture copied in front of that draw. The title's shaders are not
//! named here (nothing of the game is in this repository): the draw is known by what it is, as
//! `draw::State::native_frontend_viewport` knows the frontend's last triangle.
//!
//! [`classify`] takes [`Facts`], what the draw state says of one draw into a presented texture, and answers whether
//! the draw is the composite or which fact says it is not. It is pure: the tests build the facts by hand.

/// `D3D12_BLEND_ONE`, `D3D12_BLEND_SRC_ALPHA`, `D3D12_BLEND_INV_SRC_ALPHA`.
const BLEND_ONE: i32 = 2;
const BLEND_SRC_ALPHA: i32 = 5;
const BLEND_INV_SRC_ALPHA: i32 = 6;

/// `DXGI_FORMAT_R8G8B8A8_UNORM`, its sRGB view, `DXGI_FORMAT_B8G8R8A8_UNORM` and its sRGB view: the formats the
/// title's interface target has (the target holds colour and alpha, 8 bits each).
const INTERFACE_FORMATS: [i32; 4] = [28, 29, 87, 91];

/// One render target's blend state of a pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blend {
    pub enabled: bool,
    /// `D3D12_BLEND` of the source and the destination factors (colour).
    pub src: i32,
    pub dst: i32,
}

/// A texture as the draw sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tex {
    pub width: u64,
    pub height: u32,
    pub format: i32,
    /// A plain 2D texture: one slice, one level, no multisampling.
    pub flat: bool,
}

/// What the pixel stage reads, by kind of descriptor range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    pub srvs: u32,
    pub samplers: u32,
    pub cbvs: u32,
    pub uavs: u32,
}

/// What the state says of a draw into a texture the title presents.
#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    /// `DrawInstanced(3, 1)`: the title's one triangle (or rectangle of three vertices).
    pub triangle: bool,
    /// Colour targets bound.
    pub targets: usize,
    pub depth: bool,
    /// The presented texture drawn into.
    pub target: Option<Tex>,
    /// The one viewport's origin and size (none: not exactly one).
    pub viewport: Option<[f32; 4]>,
    pub blend: Blend,
    pub ps: Reads,
    /// The texture the pixel stage's one shader resource view names, and whether it is the target itself.
    pub source: Option<Tex>,
    pub source_is_target: bool,
    /// The first root table holds a 480-byte constant buffer whose matrix at +64 bytes is, to the bit, the
    /// projection of the title's legacy 3840x2160 canvas (the frontend's draw has it, `draw::legacy_canvas`).
    pub canvas_projection: bool,
}

/// What made a draw the composite: the canvas projection as well (the shape the frontend's last triangle has), or
/// the structure alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Match {
    Canvas,
    Structure,
}

impl Match {
    pub fn text(self) -> &'static str {
        match self {
            Match::Canvas => {
                "shape: the interface target over the frame, with the legacy canvas projection"
            }
            Match::Structure => "shape: the interface target over the frame",
        }
    }
}

/// The first fact that says a draw is not the composite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// Not one triangle, one instance.
    Triangle,
    /// Not exactly one colour target, or a depth target.
    Targets,
    /// The target is no plain 2D texture, or its size is unknown.
    Target,
    /// Not one viewport that covers the whole target from its corner.
    Viewport,
    /// The blend is not "source over" (enabled, destination factor one minus source alpha).
    Blend,
    /// The pixel stage does not read exactly one texture through one sampler and write nothing else.
    Pixel,
    /// The texture it reads is unknown, is the target, or is not an 8-bit colour texture with alpha at least half
    /// the target's size.
    Source,
}

impl Miss {
    pub fn text(self) -> &'static str {
        match self {
            Miss::Triangle => "not one triangle",
            Miss::Targets => "not one colour target without depth",
            Miss::Target => "the target is no plain 2D texture",
            Miss::Viewport => "the viewport does not cover the target",
            Miss::Blend => "the blend is not source over",
            Miss::Pixel => "the pixel stage does not read one texture through one sampler",
            Miss::Source => {
                "the texture read is not an interface-sized 8-bit colour texture with alpha"
            }
        }
    }
}

/// Whether the draw described by `facts` is the interface composite; the first fact against it if not.
///
/// What the composite is, all of it needed: one triangle drawn into the one colour target (no depth), which is the
/// texture the title presents, with one viewport over all of it; blending a texture over what is there (enabled,
/// destination factor one minus source alpha, source factor one or source alpha: the interface is premultiplied
/// or not); a pixel stage that does nothing but read one texture through one sampler; and that texture is an
/// 8-bit colour texture with alpha, not the target, no smaller than half the target in either direction (the
/// title's canvas is 3840x2160 for a 2560x1440 or 3840x2160 output). The scene's own composite into the same
/// texture reads dozens of textures and does not blend, so it is none of this.
///
/// The canvas projection ([`Facts::canvas_projection`]) is not needed, only told: with it the draw has the shape
/// the frontend's last triangle has.
pub fn classify(f: &Facts) -> Result<Match, Miss> {
    if !f.triangle {
        return Err(Miss::Triangle);
    }
    if f.targets != 1 || f.depth {
        return Err(Miss::Targets);
    }
    let target = match f.target {
        Some(t) if t.flat && t.width > 0 && t.height > 0 => t,
        _ => return Err(Miss::Target),
    };
    // (Sizes are whole numbers, held in floats exactly.)
    if f.viewport != Some([0.0, 0.0, target.width as f32, target.height as f32]) {
        return Err(Miss::Viewport);
    }
    let b = f.blend;
    if !(b.enabled
        && b.dst == BLEND_INV_SRC_ALPHA
        && (b.src == BLEND_ONE || b.src == BLEND_SRC_ALPHA))
    {
        return Err(Miss::Blend);
    }
    if f.ps.srvs != 1 || f.ps.samplers != 1 || f.ps.uavs != 0 {
        return Err(Miss::Pixel);
    }
    match f.source {
        Some(s)
            if !f.source_is_target
                && s.flat
                && INTERFACE_FORMATS.contains(&s.format)
                && s.width * 2 >= target.width
                && u64::from(s.height) * 2 >= u64::from(target.height) => {}
        _ => return Err(Miss::Source),
    }
    Ok(if f.canvas_projection {
        Match::Canvas
    } else {
        Match::Structure
    })
}

/// What `VICTORY_INTERFACE_COMPOSITE` asks of the search for the composite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// Unset, empty, `auto` or `shape`: by [`classify`].
    Shape,
    /// Two shader hashes named (`<vertex>,<pixel>`): only that pipeline, whatever its shape.
    Hashes,
    /// `0`, `off` or `none`: no draw is taken for the composite.
    Off,
}

/// The search `value` (the variable, none when unset) asks for.
pub fn search_of(value: Option<&str>) -> Search {
    let Some(value) = value.map(str::trim) else {
        return Search::Shape;
    };
    match value.to_ascii_lowercase().as_str() {
        "" | "auto" | "shape" => Search::Shape,
        "0" | "off" | "none" => Search::Off,
        _ => Search::Hashes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The composite on a 2560x1440 output: the title's 3840x2160 canvas blended over the frame.
    fn composite() -> Facts {
        Facts {
            triangle: true,
            targets: 1,
            depth: false,
            target: Some(Tex {
                width: 2560,
                height: 1440,
                format: 28,
                flat: true,
            }),
            viewport: Some([0.0, 0.0, 2560.0, 1440.0]),
            blend: Blend {
                enabled: true,
                src: BLEND_ONE,
                dst: BLEND_INV_SRC_ALPHA,
            },
            ps: Reads {
                srvs: 1,
                samplers: 1,
                cbvs: 0,
                uavs: 0,
            },
            source: Some(Tex {
                width: 3840,
                height: 2160,
                format: 28,
                flat: true,
            }),
            source_is_target: false,
            canvas_projection: true,
        }
    }

    #[test]
    fn the_composite_matches_on_each_output() {
        assert_eq!(classify(&composite()), Ok(Match::Canvas));
        // A 3840x2160 output: the canvas is the target's size.
        let mut stock = composite();
        stock.target = Some(Tex {
            width: 3840,
            height: 2160,
            format: 28,
            flat: true,
        });
        stock.viewport = Some([0.0, 0.0, 3840.0, 2160.0]);
        assert_eq!(classify(&stock), Ok(Match::Canvas));
        // A 1920x1080 output (the 1080p render of Series X).
        let mut small = composite();
        small.target = Some(Tex {
            width: 1920,
            height: 1080,
            format: 28,
            flat: true,
        });
        small.viewport = Some([0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(classify(&small), Ok(Match::Canvas));
    }

    #[test]
    fn the_blend_may_be_premultiplied_or_not_and_the_target_any_swap_format() {
        let mut straight = composite();
        straight.blend.src = BLEND_SRC_ALPHA;
        assert_eq!(classify(&straight), Ok(Match::Canvas));
        let mut hdr = composite();
        // A 10-bit or half-float presented texture.
        for format in [24, 10, 87] {
            hdr.target = Some(Tex {
                width: 2560,
                height: 1440,
                format,
                flat: true,
            });
            assert_eq!(classify(&hdr), Ok(Match::Canvas), "format {format}");
        }
        let mut bgra = composite();
        bgra.source = Some(Tex {
            width: 3840,
            height: 2160,
            format: 87,
            flat: true,
        });
        assert_eq!(classify(&bgra), Ok(Match::Canvas));
    }

    #[test]
    fn without_the_canvas_projection_the_structure_still_matches() {
        let mut other = composite();
        other.canvas_projection = false;
        assert_eq!(classify(&other), Ok(Match::Structure));
    }

    #[test]
    fn what_is_not_one_triangle_into_one_colour_target_is_none() {
        let mut f = composite();
        f.triangle = false;
        assert_eq!(classify(&f), Err(Miss::Triangle));
        let mut f = composite();
        f.targets = 2;
        assert_eq!(classify(&f), Err(Miss::Targets));
        f.targets = 0;
        assert_eq!(classify(&f), Err(Miss::Targets));
        let mut f = composite();
        f.depth = true;
        assert_eq!(classify(&f), Err(Miss::Targets));
        let mut f = composite();
        f.target = None;
        assert_eq!(classify(&f), Err(Miss::Target));
        f.target = Some(Tex {
            width: 2560,
            height: 1440,
            format: 28,
            flat: false,
        });
        assert_eq!(classify(&f), Err(Miss::Target));
    }

    #[test]
    fn the_viewport_must_cover_the_whole_target_from_its_corner() {
        for viewport in [
            None,
            Some([0.0, 0.0, 3840.0, 2160.0]),
            Some([0.0, 0.0, 2560.0, 1080.0]),
            Some([10.0, 0.0, 2560.0, 1440.0]),
            Some([0.0, 4.0, 2560.0, 1440.0]),
        ] {
            let mut f = composite();
            f.viewport = viewport;
            assert_eq!(classify(&f), Err(Miss::Viewport), "{viewport:?}");
        }
    }

    #[test]
    fn only_source_over_blending_is_the_composite() {
        let blend = |enabled, src, dst| Blend { enabled, src, dst };
        for b in [
            // Off: the scene's own composite and the passes that replace what is there.
            blend(false, BLEND_ONE, BLEND_INV_SRC_ALPHA),
            blend(false, BLEND_ONE, 1),
            // Additive (the bloom and glow passes).
            blend(true, BLEND_ONE, BLEND_ONE),
            // Source alpha into nothing, or into the source colour.
            blend(true, BLEND_SRC_ALPHA, 1),
            blend(true, 1, BLEND_INV_SRC_ALPHA),
            blend(true, 3, BLEND_INV_SRC_ALPHA),
        ] {
            let mut f = composite();
            f.blend = b;
            assert_eq!(classify(&f), Err(Miss::Blend), "{b:?}");
        }
    }

    #[test]
    fn the_pixel_stage_reads_one_texture_through_one_sampler_and_writes_nothing_else() {
        let reads = |srvs, samplers, uavs| Reads {
            srvs,
            samplers,
            cbvs: 0,
            uavs,
        };
        // The scene's composite reads dozens of textures.
        for r in [
            reads(24, 3, 0),
            reads(0, 1, 0),
            reads(2, 1, 0),
            reads(1, 0, 0),
            reads(1, 2, 0),
            reads(1, 1, 1),
        ] {
            let mut f = composite();
            f.ps = r;
            assert_eq!(classify(&f), Err(Miss::Pixel), "{r:?}");
        }
        // Constants in the pixel stage do not change it.
        let mut f = composite();
        f.ps.cbvs = 2;
        assert_eq!(classify(&f), Ok(Match::Canvas));
    }

    #[test]
    fn the_texture_read_is_an_interface_sized_eight_bit_colour_texture() {
        let source = |width, height, format, flat| {
            Some(Tex {
                width,
                height,
                format,
                flat,
            })
        };
        for (s, is_target) in [
            (None, false),
            // The target itself.
            (source(2560, 1440, 28, true), true),
            // A tenth of the target (a bloom level, a luminance pyramid).
            (source(256, 144, 28, true), false),
            // A 10-bit scene texture or a half-float one.
            (source(3840, 2160, 24, true), false),
            (source(3840, 2160, 10, true), false),
            // Not a plain texture.
            (source(3840, 2160, 28, false), false),
            // A depth format.
            (source(3840, 2160, 40, true), false),
        ] {
            let mut f = composite();
            f.source = s;
            f.source_is_target = is_target;
            assert_eq!(classify(&f), Err(Miss::Source), "{s:?} {is_target}");
        }
        // Half the target is the smallest: a 1920x1080 canvas under a 3840x2160 output.
        let mut f = composite();
        f.target = Some(Tex {
            width: 3840,
            height: 2160,
            format: 28,
            flat: true,
        });
        f.viewport = Some([0.0, 0.0, 3840.0, 2160.0]);
        f.source = source(1920, 1080, 28, true);
        assert_eq!(classify(&f), Ok(Match::Canvas));
        f.source = source(1919, 1080, 28, true);
        assert_eq!(classify(&f), Err(Miss::Source));
    }

    #[test]
    fn the_first_fact_against_it_is_named() {
        // A draw that is wrong in several ways says the first: the scene's composite (many textures, no blend)
        // says its blend before its pixel stage.
        let mut scene = composite();
        scene.blend.enabled = false;
        scene.ps = Reads {
            srvs: 24,
            samplers: 3,
            cbvs: 3,
            uavs: 0,
        };
        scene.source = Some(Tex {
            width: 1280,
            height: 720,
            format: 24,
            flat: true,
        });
        assert_eq!(classify(&scene), Err(Miss::Blend));
        for miss in [
            Miss::Triangle,
            Miss::Targets,
            Miss::Target,
            Miss::Viewport,
            Miss::Blend,
            Miss::Pixel,
            Miss::Source,
        ] {
            assert!(!miss.text().is_empty());
        }
    }

    #[test]
    fn the_variable_asks_for_the_shape_hashes_or_nothing() {
        assert_eq!(search_of(None), Search::Shape);
        for value in ["", " ", "auto", "AUTO", "shape", " Shape "] {
            assert_eq!(search_of(Some(value)), Search::Shape, "{value:?}");
        }
        for value in ["0", "off", "Off", "none"] {
            assert_eq!(search_of(Some(value)), Search::Off, "{value:?}");
        }
        for value in ["vertex-id,pixel-id", "one-id"] {
            assert_eq!(search_of(Some(value)), Search::Hashes, "{value:?}");
        }
    }
}

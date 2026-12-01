//! LIGHT2: a world-space cache of the indirect light (`VICTORY_LIGHT_CACHE=1`, diagnostics builds, off by default).
//!
//! The stand-in of [`crate::ambient`] is screen-space: every point is lit by the mean of what the camera sees this
//! frame and a slow mean of the last seconds. Nothing off screen, nothing that stays when the camera turns. This
//! keeps what the camera has seen in the world, in a camera-centred clipmap of probes (3 cascades of 32 x 32 x 32,
//! cells of 0.5, 1 and 2 m), and the ambient pass can read it back at any point of the picture.
//!
//! Each probe keeps what the stand-in's own gather works out for a point, but over time and in world space: the
//! weighted mean radiance around it and the first-order term (how the radiance changes with the direction), as the
//! moments `sum w`, `sum w L`, `sum w w_dir`, `sum w L w_dir` over the surfaces the camera has seen. The surfaces
//! are the 64 x 36 cells of the light the visible surfaces send out (`CS_CacheScreenSpaceRadiance`, the frame
//! before) placed in the world with the title's depth and the camera the probe of `crate::camera_probe` found.
//! Moments, not an irradiance, so that merging two frames is exactly the sum of both (the temporal blend) and the
//! probe can say how much of the sphere it has seen (`sum w`, in steradians: the confidence).
//!
//! This file is the part without a device (the grid, the clipmap's scrolling, the probe's maths, the plan of a
//! frame: tested with made-up data) and the HLSL that does the same on the card; `ambient.rs` records the passes
//! and reads the cache in its raise pass. See `memory/tasks/light2.md` for the design and the pilot plan.

#![allow(dead_code)]

/// Cascades: each has `RES` probes a side and cells twice the size of the one before it.
pub(crate) const CASCADES: usize = 3;
pub(crate) const RES: i32 = 32;
/// The size of a cell of cascade 0, in metres.
pub(crate) const BASE_CELL: f64 = 0.5;
/// A window follows the camera once its centre is this many cells away on an axis.
pub(crate) const RECENTRE_STEP: i32 = 2;
/// Floats and bytes a probe keeps: `W`, mean (3), mean direction (3), the moment of each channel (3 x 3).
pub(crate) const PROBE_FLOATS: usize = 16;
pub(crate) const PROBE_BYTES: u64 = 64;
/// The cells the ambient pass keeps (64 x 36) and the bytes of one placed sample (two float4).
pub(crate) const SAMPLES: usize = 64 * 36;
pub(crate) const SAMPLE_BYTES: u64 = 32;
/// A probe has seen enough of its surroundings at this many steradians (full confidence), and keeps at most `W_MAX`
/// of history (the temporal blend's weight of the past: a probe that keeps seeing the same sr moves at `sr / W_MAX` a frame).
pub(crate) const W_FULL: f32 = 1.0;
pub(crate) const W_MAX: f32 = 16.0;
/// A cascade updates one frame in `1 << c`.
pub(crate) fn due(c: usize, frame: u64) -> bool {
    frame % (1u64 << c) == 0
}
/// The most the cache may add to the estimate of a point, as a multiple of the estimate (the loop of radiance, cache
/// and radiance is bounded by it), and the offset along the normal at which a surface reads it (in cells).
pub(crate) const CAP: f32 = 4.0;
pub(crate) const NORMAL_BIAS: f32 = 0.75;
/// The camera may be this old (frames) for the cache to use it.
pub(crate) const MAX_CAMERA_AGE: u64 = 12;
/// A jump of the eye bigger than this plus [`CUT_PER_FRAME`] a frame since the sample before is a cut (cutscene, teleport).
pub(crate) const CUT_METRES: f64 = 8.0;
pub(crate) const CUT_PER_FRAME: f64 = 1.5;
/// The window of metres the shader's maths is done in (relative to a rebase point, so f32 keeps its millimetres).
pub(crate) const REBASE_STEP: f64 = 256.0;
pub(crate) const REBASE_FAR: f64 = 400.0;

/// Bytes of the cache's buffer: the placed samples, then the cascades.
pub(crate) const fn buffer_bytes() -> u64 {
    SAMPLES as u64 * SAMPLE_BYTES + CASCADES as u64 * (RES as u64).pow(3) * PROBE_BYTES
}

/// Where cascade `c` starts in the buffer, in float4s (as the shader has it).
pub(crate) const fn cascade_base(c: usize) -> u64 {
    2 * SAMPLES as u64 + c as u64 * (RES as u64).pow(3) * 4
}

pub(crate) type V3 = [f64; 3];

pub(crate) fn cell_size(c: usize) -> f64 {
    BASE_CELL * f64::from(1u32 << c)
}

/// The cell of cascade `c` that holds the world point `p`.
pub(crate) fn world_to_cell(p: V3, c: usize) -> [i32; 3] {
    let s = cell_size(c);
    p.map(|v| (v / s).floor() as i32)
}

/// The centre of a cell of cascade `c`.
pub(crate) fn cell_center(cell: [i32; 3], c: usize) -> V3 {
    let s = cell_size(c);
    cell.map(|v| (f64::from(v) + 0.5) * s)
}

fn posmod(v: i32) -> i32 {
    v.rem_euclid(RES)
}

/// The slot (x, y, z in 0..RES) a cell has in the toroidal storage.
pub(crate) fn slot_of(cell: [i32; 3]) -> [u32; 3] {
    cell.map(|v| posmod(v) as u32)
}

pub(crate) fn slot_index(slot: [u32; 3]) -> u32 {
    let n = RES as u32;
    slot[0] + n * (slot[1] + n * slot[2])
}

/// The window moves to follow the camera's cell, in steps: per axis, once the camera is `step` cells or more from the
/// window's centre, the window is centred on it again. Else it stays (no work, no probe discarded).
pub(crate) fn recentre(origin: [i32; 3], camera_cell: [i32; 3], step: i32) -> [i32; 3] {
    let mut to = origin;
    for a in 0..3 {
        let d = camera_cell[a] - (origin[a] + RES / 2);
        if d.abs() >= step {
            to[a] += d;
        }
    }
    to
}

/// The cell the slot holds when the window starts at `origin`: the one of the window that has that slot.
pub(crate) fn cell_of_slot(slot: [u32; 3], origin: [i32; 3]) -> [i32; 3] {
    let mut cell = [0; 3];
    for a in 0..3 {
        cell[a] = origin[a] + posmod(slot[a] as i32 - origin[a]);
    }
    cell
}

pub(crate) fn in_window(cell: [i32; 3], origin: [i32; 3]) -> bool {
    (0..3).all(|a| cell[a] >= origin[a] && cell[a] < origin[a] + RES)
}

/// Whether the slot holds another cell after the window moved from `old` to `new` (its probe must start again).
pub(crate) fn slot_is_new(slot: [u32; 3], old: [i32; 3], new: [i32; 3]) -> bool {
    cell_of_slot(slot, old) != cell_of_slot(slot, new)
}

/// How many cells of the point `p` (in cell units, fractional) are between it and the nearest edge of the window.
pub(crate) fn edge_distance(p: V3, origin: [i32; 3]) -> f64 {
    let mut least = f64::MAX;
    for a in 0..3 {
        least = least
            .min(p[a] - f64::from(origin[a]))
            .min(f64::from(origin[a] + RES) - p[a]);
    }
    least
}

/// The cells from the edge a cascade is trusted from, and the span over which it hands over to the coarser one.
pub(crate) const EDGE_FROM: f64 = 2.0;
pub(crate) const EDGE_SPAN: f64 = 2.0;

/// The cascade that serves the world point `p`: the finest with the point at least [`EDGE_FROM`] cells inside it, and
/// the share of the answer that is its own (the rest comes from the next coarser one).
pub(crate) fn pick_cascade(p: V3, origins: &[[i32; 3]; CASCADES]) -> Option<(usize, f64)> {
    for (c, origin) in origins.iter().enumerate() {
        let s = cell_size(c);
        let edge = edge_distance(p.map(|v| v / s), *origin);
        if edge >= EDGE_FROM {
            let own = if c + 1 < CASCADES {
                ((edge - EDGE_FROM) / EDGE_SPAN).clamp(0.0, 1.0)
            } else {
                1.0
            };
            return Some((c, own));
        }
    }
    None
}

/// What one probe holds (see the file's text); the moments are normalised by `w`.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Probe {
    /// The steradians of surface seen, up to [`W_MAX`].
    pub(crate) w: f32,
    pub(crate) mean: [f32; 3],
    /// The mean of the directions to the samples.
    pub(crate) omega: [f32; 3],
    /// Per channel: the mean of radiance x direction.
    pub(crate) moment: [[f32; 3]; 3],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A sample as a probe sees it: the weight (steradians), the radiance and the unit-ish direction to it.
pub(crate) type Seen = (f32, [f32; 3], [f32; 3]);

impl Probe {
    /// The moments of the samples a probe at `at` sees in one frame: `w = area x valid / (d^2 + r^2)`, the
    /// direction softened as the stand-in's gather does (`d / sqrt(d^2 + r^2 / 4)`).
    pub(crate) fn of_samples(samples: impl IntoIterator<Item = Seen>) -> Probe {
        let (mut w, mut l, mut om, mut m) = (0.0f64, [0.0f64; 3], [0.0f64; 3], [[0.0f64; 3]; 3]);
        for (sw, sl, sd) in samples {
            let sw = f64::from(sw);
            w += sw;
            for c in 0..3 {
                l[c] += sw * f64::from(sl[c]);
                om[c] += sw * f64::from(sd[c]);
                for a in 0..3 {
                    m[c][a] += sw * f64::from(sl[c]) * f64::from(sd[a]);
                }
            }
        }
        if w <= 1e-6 {
            return Probe::default();
        }
        let n = |v: f64| (v / w) as f32;
        Probe {
            w: w as f32,
            mean: l.map(n),
            omega: om.map(n),
            moment: m.map(|row| row.map(n)),
        }
    }

    /// This frame's `new` merged into what the probe keeps: the mean of both weighted by the weights (the history
    /// capped at [`W_MAX`], which sets how fast the probe follows a change), the weight is the sum, capped.
    pub(crate) fn merge(self, new: Probe) -> Probe {
        if new.w <= 1e-6 {
            return self;
        }
        let a = new.w / (self.w + new.w);
        let mix = |old: f32, now: f32| old + a * (now - old);
        let mut out = Probe {
            w: (self.w + new.w).min(W_MAX),
            ..Probe::default()
        };
        for c in 0..3 {
            out.mean[c] = mix(self.mean[c], new.mean[c]);
            out.omega[c] = mix(self.omega[c], new.omega[c]);
            for k in 0..3 {
                out.moment[c][k] = mix(self.moment[c][k], new.moment[c][k]);
            }
        }
        out
    }

    /// How much of the sphere it has seen, 0 to 1.
    pub(crate) fn confidence(&self) -> f32 {
        (self.w / W_FULL).clamp(0.0, 1.0)
    }

    /// The light a surface facing `n` gets, in the unit of the radiance: the mean plus the first-order term
    /// (`cov(L, dir) . n` per channel, scaled by `direction`), held within 0.2 and 2.5 of the mean as the stand-in's
    /// estimate is (`ambient.rs`: `clamp(found, 0.2 all, 2.5 all)`).
    pub(crate) fn light(&self, n: [f32; 3], direction: f32) -> [f32; 3] {
        let mut out = [0.0; 3];
        for c in 0..3 {
            let cov = [
                self.moment[c][0] - self.mean[c] * self.omega[0],
                self.moment[c][1] - self.mean[c] * self.omega[1],
                self.moment[c][2] - self.mean[c] * self.omega[2],
            ];
            out[c] = (self.mean[c] + direction * dot(cov, n))
                .clamp(0.2 * self.mean[c], 2.5 * self.mean[c]);
        }
        out
    }

    /// The probe as the card keeps it (four float4s; the shader unpacks the same order).
    pub(crate) fn to_floats(&self) -> [f32; PROBE_FLOATS] {
        let mut f = [0.0; PROBE_FLOATS];
        f[0] = self.w;
        f[1..4].copy_from_slice(&self.mean);
        f[4..7].copy_from_slice(&self.omega);
        f[7..10].copy_from_slice(&self.moment[0]);
        f[10..13].copy_from_slice(&self.moment[1]);
        f[13..16].copy_from_slice(&self.moment[2]);
        f
    }

    pub(crate) fn from_floats(f: &[f32; PROBE_FLOATS]) -> Probe {
        Probe {
            w: f[0],
            mean: [f[1], f[2], f[3]],
            omega: [f[4], f[5], f[6]],
            moment: [
                [f[7], f[8], f[9]],
                [f[10], f[11], f[12]],
                [f[13], f[14], f[15]],
            ],
        }
    }
}

/// The weight of a sample of `area` m^2 (0: not valid) at `d` from a probe whose cell is `cell` m: its solid angle,
/// softened by the cell (a probe inside a wall's cell is not infinitely lit by it) and by the patch's own size.
pub(crate) fn sample_weight(area: f32, d2: f32, cell: f32) -> f32 {
    area / (d2 + softening(area, cell))
}

pub(crate) fn softening(area: f32, cell: f32) -> f32 {
    0.36 * cell * cell + 4.0 * area
}

/// What the plan needs of the title's camera (so that it is tested without one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Eye {
    pub(crate) pos: V3,
    pub(crate) forward: V3,
    pub(crate) right: V3,
    pub(crate) up: V3,
    pub(crate) tan_x: f64,
    pub(crate) tan_y: f64,
    /// Depth is `depth_a + depth_b / z` (z along the forward axis).
    pub(crate) depth_a: f64,
    pub(crate) depth_b: f64,
    pub(crate) fov_v_deg: f64,
    pub(crate) aspect: f64,
    /// The camera sits at the origin (a title that renders relative to it: no world position).
    pub(crate) relative: bool,
}

#[cfg(any(test, all(windows, feature = "diagnostics")))]
impl From<&crate::camera::Camera> for Eye {
    fn from(c: &crate::camera::Camera) -> Eye {
        Eye {
            pos: c.pos,
            forward: c.forward,
            right: c.right,
            up: c.up,
            tan_x: 1.0 / c.sx,
            tan_y: 1.0 / c.sy,
            depth_a: c.depth_a,
            depth_b: c.depth_b,
            fov_v_deg: c.fov_v_deg,
            aspect: c.aspect,
            relative: c.relative(),
        }
    }
}

/// What to do this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plan {
    /// Start every probe again (the first frame, a cut, a new rebase point).
    pub(crate) reset: bool,
    /// The point the shader's coordinates are relative to, in metres (multiples of [`REBASE_STEP`]).
    pub(crate) rebase: [i64; 3],
    /// The window of each cascade, in cells of that cascade relative to the rebase point, and how far each moved.
    pub(crate) origins: [[i32; 3]; CASCADES],
    pub(crate) moved: [[i32; 3]; CASCADES],
    /// Cascades that update this frame.
    pub(crate) due: [bool; CASCADES],
}

/// The eye in the rebased coordinates.
pub(crate) fn rebased(pos: V3, rebase: [i64; 3]) -> V3 {
    [
        pos[0] - rebase[0] as f64,
        pos[1] - rebase[1] as f64,
        pos[2] - rebase[2] as f64,
    ]
}

/// The state the plan follows from frame to frame.
#[derive(Default)]
pub(crate) struct Tracker {
    rebase: Option<[i64; 3]>,
    origins: [[i32; 3]; CASCADES],
    last: Option<(u64, Eye)>,
    /// The frame a plan was made for last (a program that runs twice in a frame is planned once).
    planned: Option<u64>,
}

fn dist(a: V3, b: V3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Tracker {
    /// The plan for the frame `now`, from the camera sampled at `sampled` (frame number), or why there is none.
    /// `Ok(None)`: this frame was planned already.
    pub(crate) fn plan(
        &mut self,
        eye: &Eye,
        sampled: u64,
        now: u64,
    ) -> Result<Option<Plan>, &'static str> {
        if eye.relative {
            return Err("the camera is camera-relative (the title's matrix has no world position)");
        }
        if now.saturating_sub(sampled) > MAX_CAMERA_AGE {
            return Err(
                "the camera sample is too old (raise VICTORY_CAMERA_PROBE_EVERY's rate or look at the probe's log)",
            );
        }
        if self.planned == Some(now) {
            return Ok(None);
        }
        self.planned = Some(now);
        let mut reset = self.rebase.is_none();
        if let Some((then, was)) = self.last {
            let frames = sampled.saturating_sub(then);
            let lens = (eye.fov_v_deg - was.fov_v_deg).abs() > 1.0
                || (eye.aspect - was.aspect).abs() > 0.01;
            let jump = dist(eye.pos, was.pos) > CUT_METRES + CUT_PER_FRAME * frames as f64;
            reset |= lens || jump;
        }
        self.last = Some((sampled, *eye));
        let far = self
            .rebase
            .is_none_or(|r| dist(eye.pos, [r[0] as f64, r[1] as f64, r[2] as f64]) > REBASE_FAR);
        if far {
            self.rebase = Some(
                eye.pos
                    .map(|v| (v / REBASE_STEP).round() as i64 * REBASE_STEP as i64),
            );
            reset = true;
        }
        let rebase = self.rebase.unwrap_or_default();
        let at = rebased(eye.pos, rebase);
        let mut moved = [[0; 3]; CASCADES];
        let mut due_now = [false; CASCADES];
        for c in 0..CASCADES {
            due_now[c] = reset || due(c, now);
            let center = world_to_cell(at, c);
            let was = self.origins[c];
            let to = if reset {
                center.map(|v| v - RES / 2)
            } else if due_now[c] {
                recentre(was, center, RECENTRE_STEP)
            } else {
                was
            };
            moved[c] = [to[0] - was[0], to[1] - was[1], to[2] - was[2]];
            self.origins[c] = to;
        }
        Ok(Some(Plan {
            reset,
            rebase,
            origins: self.origins,
            moved,
            due: due_now,
        }))
    }
}

/// Where each root constant the cache adds sits, in dwords from the 18 the stand-in has (the shader's `cbuffer`
/// continues there: `ambient.rs`'s `Set`). 34 dwords: 52 in all, which with the root signature's tables and
/// views is 60 of the 64 a root signature may have.
pub(crate) const WORDS: usize = 34;
pub(crate) const AT_GAIN: usize = 0;
pub(crate) const AT_VIEW: usize = 1;
/// Bit 0: a camera is known and the cache is updated; bit 1: the picture reads the cache.
pub(crate) const AT_ON: usize = 2;
/// Bits 0..3: cascade c updates; bits 4..7: cascade c starts again (all of its probes).
pub(crate) const AT_FLAGS: usize = 3;
pub(crate) const AT_TAN_X: usize = 4;
/// The cascade the next dispatch works on (set between the dispatches).
pub(crate) const AT_CASCADE: usize = 5;
pub(crate) const AT_EYE: usize = 6;
pub(crate) const AT_DEPTH_B: usize = 9;
pub(crate) const AT_RIGHT: usize = 10;
pub(crate) const AT_DEPTH_A: usize = 13;
pub(crate) const AT_UP: usize = 14;
pub(crate) const AT_FWD: usize = 18;
pub(crate) const AT_TAN_Y: usize = 21;
pub(crate) const AT_ORIGINS: usize = 22;
/// The dword index, in the stand-in's whole constant block, of [`AT_CASCADE`].
pub(crate) const CASCADE_DWORD: u32 = (18 + AT_CASCADE) as u32;

/// A signed byte per axis in 24 bits: how far a window moved (more than a window's width: the cascade starts again).
pub(crate) fn pack_moved(m: [i32; 3]) -> u32 {
    let b = |v: i32| (v.clamp(-127, 127) as i8 as u8) as u32;
    b(m[0]) | b(m[1]) << 8 | b(m[2]) << 16
}

pub(crate) fn unpack_moved(w: u32) -> [i32; 3] {
    let s = |sh: u32| i32::from(((w >> sh) & 0xff) as u8 as i8);
    [s(0), s(8), s(16)]
}

/// The constants of a frame. `plan`: this frame's (none: the cache is not updated, e.g. a second dispatch of the
/// frame, and the ones before are used); `gain` and `view`: what the picture does with the cache.
pub(crate) fn constants(plan: &Plan, eye: &Eye, gain: f32, view: u32, read: bool) -> [u32; WORDS] {
    let mut w = [0u32; WORDS];
    w[AT_GAIN] = gain.to_bits();
    w[AT_VIEW] = view;
    w[AT_ON] = 1 | (u32::from(read) << 1);
    let mut flags = 0u32;
    for c in 0..CASCADES {
        let wide = plan.moved[c].iter().any(|d| d.abs() >= RES);
        if plan.due[c] {
            flags |= 1 << c;
        }
        if plan.reset || wide {
            flags |= 1 << (4 + c);
        }
    }
    w[AT_FLAGS] = flags;
    w[AT_TAN_X] = (eye.tan_x as f32).to_bits();
    let at = rebased(eye.pos, plan.rebase);
    let put = |w: &mut [u32; WORDS], i: usize, v: V3| {
        for k in 0..3 {
            w[i + k] = (v[k] as f32).to_bits();
        }
    };
    put(&mut w, AT_EYE, at);
    put(&mut w, AT_RIGHT, eye.right);
    put(&mut w, AT_UP, eye.up);
    put(&mut w, AT_FWD, eye.forward);
    w[AT_DEPTH_B] = (eye.depth_b as f32).to_bits();
    w[AT_DEPTH_A] = (eye.depth_a as f32).to_bits();
    w[AT_TAN_Y] = (eye.tan_y as f32).to_bits();
    for c in 0..CASCADES {
        for k in 0..3 {
            w[AT_ORIGINS + 4 * c + k] = plan.origins[c][k] as u32;
        }
        let moved = if plan.moved[c].iter().any(|d| d.abs() >= RES) {
            [0; 3]
        } else {
            plan.moved[c]
        };
        w[AT_ORIGINS + 4 * c + 3] = pack_moved(moved);
    }
    w
}

/// The light a surface at `p` (world metres relative to the rebase point) facing `n` is given by a CPU copy of the
/// whole read: the finest cascade that holds it, a trilinear blend of the 8 probes weighted by their confidence,
/// the next coarser one at the edge. Returns the light and the confidence (0 to 1). `probe(c, cell)` is the probe
/// of cascade `c` that has that cell (its slot's).
pub(crate) fn read(
    p: V3,
    n: [f32; 3],
    origins: &[[i32; 3]; CASCADES],
    direction: f32,
    probe: &dyn Fn(usize, [i32; 3]) -> Probe,
) -> ([f32; 3], f32) {
    let Some((c0, own)) = pick_cascade(p, origins) else {
        return ([0.0; 3], 0.0);
    };
    let one = |c: usize| -> ([f32; 3], f32) {
        let s = cell_size(c);
        let q: V3 =
            [0, 1, 2].map(|a| (p[a] + f64::from(n[a]) * f64::from(NORMAL_BIAS) * s) / s - 0.5);
        let i0 = q.map(|v| v.floor() as i32);
        let f = [0, 1, 2].map(|a| (q[a] - f64::from(i0[a])) as f32);
        let (mut acc, mut wsum, mut csum) = ([0.0f32; 3], 0.0f32, 0.0f32);
        for k in 0..8 {
            let bit = [k & 1, (k >> 1) & 1, k >> 2];
            let tw: f32 = (0..3)
                .map(|a| if bit[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            let cell = [0, 1, 2].map(|a| i0[a] + bit[a]);
            let pr = probe(c, cell);
            let cf = pr.confidence();
            let l = pr.light(n, direction);
            let w = tw * cf;
            for ch in 0..3 {
                acc[ch] += w * l[ch];
            }
            wsum += w;
            csum += w;
        }
        if wsum <= 1e-6 {
            return ([0.0; 3], 0.0);
        }
        (acc.map(|v| v / wsum), csum)
    };
    let (a, ca) = one(c0);
    if own >= 1.0 || c0 + 1 >= CASCADES {
        return (a, ca);
    }
    let (b, cb) = one(c0 + 1);
    let (wa, wb) = (own as f32 * ca, (1.0 - own as f32) * cb);
    let s = (wa + wb).max(1e-6);
    ([0, 1, 2].map(|ch| (a[ch] * wa + b[ch] * wb) / s), wa + wb)
}

/// The HLSL the ambient passes get when the cache is on (see `ambient.rs`: it replaces the marker line of its
/// source). The constants continue its `Set` block at dword 18; the cache's buffer is `u3`.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) const HLSL: &str = include_str!("lightcache.hlsl");

/// `VICTORY_LIGHT_CACHE=1`: the cache is on (diagnostics builds; it needs the camera probe).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::defaults::var("VICTORY_LIGHT_CACHE").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!(
                cascades = CASCADES,
                probes_a_side = RES,
                cell_sizes_m = ?[cell_size(0), cell_size(1), cell_size(2)],
                vram_bytes = buffer_bytes(),
                "VICTORY_LIGHT_CACHE: a world-space cache of the indirect light is kept (needs the camera probe, which it turns on); VICTORY_LIGHT_CACHE_GAIN reads it, _VIEW shows it"
            );
        }
        on
    })
}

/// `VICTORY_LIGHT_CACHE_GAIN`: how much of the picture's indirect light is the cache's, 0 (default: none, the
/// cache is kept but not read) to 1 (where it is confident, all of it); above 1 it is also multiplied. 0 to 8.
fn parse_gain(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &f32| v.is_finite() && (0.0..=8.0).contains(v))
        .unwrap_or(0.0)
}

/// `VICTORY_LIGHT_CACHE_VIEW`: 0 off; 1 the cache's light alone on every surface (red where it has nothing); 2 its
/// confidence (red none, green full); 3 the cascade that serves each point (red, green, blue; black none);
/// 4 the left half of the picture as 1, the right as it is. Anything else is 0.
fn parse_view(text: Option<&str>) -> u32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &u32| *v <= 4)
        .unwrap_or(0)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn gain() -> f32 {
    crate::ab::live_value!("VICTORY_LIGHT_CACHE_GAIN", f32, parse_gain)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn view() -> u32 {
    crate::ab::live_value!("VICTORY_LIGHT_CACHE_VIEW", u32, parse_view)
}

#[cfg(all(windows, feature = "diagnostics"))]
mod per_frame {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Book {
        tracker: Tracker,
        eye: Option<Eye>,
        /// The constants of the frame being recorded, for a second dispatch of the same frame.
        words: Option<[u32; WORDS]>,
        updated: u64,
        read: u64,
        resets: u64,
        skipped: HashMap<&'static str, u64>,
        told: Vec<&'static str>,
    }

    static BOOK: Mutex<Option<Book>> = Mutex::new(None);

    /// What the pass records this frame: the constants and, if the cache is updated, the plan.
    pub(crate) struct Frame {
        pub(crate) words: [u32; WORDS],
        pub(crate) plan: Option<Plan>,
    }

    /// The cache's constants for this frame, or why nothing is recorded (told once, counted).
    pub(crate) fn begin(now: u64) -> Result<Frame, &'static str> {
        let mut guard = BOOK.lock().unwrap_or_else(|e| e.into_inner());
        let book = guard.get_or_insert_with(Book::default);
        let skip = |book: &mut Book, why: &'static str| {
            *book.skipped.entry(why).or_default() += 1;
            if !book.told.contains(&why) {
                book.told.push(why);
                tracing::warn!(
                    frame = now,
                    why,
                    "light cache: not updated (VICTORY_LIGHT_CACHE)"
                );
            }
            Err(why)
        };
        let Some(latest) = crate::camera_probe::latest() else {
            return skip(
                book,
                "no confident camera yet (the camera probe has not found a view-projection of score 60 or more)",
            );
        };
        let eye = Eye::from(&latest.camera);
        let planned = match book.tracker.plan(&eye, latest.frame, now) {
            Ok(p) => p,
            Err(why) => return skip(book, why),
        };
        book.eye = Some(eye);
        let (gain, view) = (gain(), view());
        let read = gain > 0.0 || view > 0;
        match planned {
            Some(plan) => {
                book.updated += 1;
                book.read += u64::from(read);
                if plan.reset {
                    book.resets += 1;
                    tracing::info!(frame = now, rebase = ?plan.rebase, "light cache: every probe starts again (first frame, a cut, or a new rebase point)");
                }
                let words = constants(&plan, &eye, gain, view, read);
                book.words = Some(words);
                Ok(Frame {
                    words,
                    plan: Some(plan),
                })
            }
            None => match book.words {
                Some(words) => Ok(Frame { words, plan: None }),
                None => skip(book, "no plan for this frame"),
            },
        }
    }

    pub(crate) fn report(frame: u64) {
        let guard = BOOK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(book) = guard.as_ref() else {
            return;
        };
        let skipped: Vec<String> = book
            .skipped
            .iter()
            .map(|(why, n)| format!("{n} x {why}"))
            .collect();
        tracing::info!(
            frame,
            updated = book.updated,
            read = book.read,
            resets = book.resets,
            skipped = ?skipped,
            "light cache: frames updated, frames the picture read it, starts again, and frames skipped by why"
        );
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) use per_frame::{Frame, begin, report};

#[cfg(test)]
mod tests {
    use super::*;

    fn eye_at(pos: V3) -> Eye {
        Eye {
            pos,
            forward: [0.0, 0.0, 1.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            tan_x: 1.0,
            tan_y: 0.5625,
            depth_a: 0.0,
            depth_b: 0.1,
            fov_v_deg: 60.0,
            aspect: 16.0 / 9.0,
            relative: false,
        }
    }

    #[test]
    fn a_point_is_in_the_cell_that_holds_it_at_every_scale() {
        assert_eq!(world_to_cell([0.0, 0.0, 0.0], 0), [0, 0, 0]);
        assert_eq!(world_to_cell([0.49, 0.5, -0.01], 0), [0, 1, -1]);
        assert_eq!(world_to_cell([0.99, 1.0, -0.01], 1), [0, 1, -1]);
        assert_eq!(world_to_cell([3.9, 4.0, -4.1], 3), [0, 1, -2]);
        for c in 0..CASCADES {
            let p = [12.34, -7.89, 3.21];
            let cell = world_to_cell(p, c);
            let mid = cell_center(cell, c);
            let s = cell_size(c);
            for a in 0..3 {
                assert!(
                    (mid[a] - p[a]).abs() <= s / 2.0 + 1e-9,
                    "cascade {c} axis {a}"
                );
            }
            assert_eq!(world_to_cell(mid, c), cell);
        }
        assert_eq!([cell_size(0), cell_size(1), cell_size(2)], [0.5, 1.0, 2.0]);
    }

    #[test]
    fn slots_are_toroidal_and_every_cell_of_a_window_has_its_own() {
        assert_eq!(slot_of([0, 0, 0]), [0, 0, 0]);
        assert_eq!(slot_of([-1, RES, RES + 5]), [31, 0, 5]);
        let origin = [-17, 40, 3];
        let mut seen = std::collections::HashSet::new();
        for x in 0..RES {
            for y in 0..RES {
                for z in 0..RES {
                    let cell = [origin[0] + x, origin[1] + y, origin[2] + z];
                    assert!(in_window(cell, origin));
                    assert!(seen.insert(slot_index(slot_of(cell))));
                    // The slot's cell under this window is the cell.
                    assert_eq!(cell_of_slot(slot_of(cell), origin), cell);
                }
            }
        }
        assert_eq!(seen.len(), (RES as usize).pow(3));
        assert!(!in_window([origin[0] + RES, origin[1], origin[2]], origin));
        assert!(!in_window([origin[0] - 1, origin[1], origin[2]], origin));
    }

    #[test]
    fn the_window_follows_the_camera_in_steps_and_keeps_what_it_can() {
        let o = [0, 0, 0];
        // Within a step of the centre: nothing moves.
        assert_eq!(recentre(o, [RES / 2 + 1, RES / 2, RES / 2 - 1], 2), o);
        // Two cells off on x: the window is centred on the camera again on that axis only.
        assert_eq!(recentre(o, [RES / 2 + 2, RES / 2, RES / 2], 2), [2, 0, 0]);
        assert_eq!(
            recentre(o, [RES / 2 - 5, RES / 2 + 3, RES / 2], 2),
            [-5, 3, 0]
        );
        // A slot is new exactly where the cell it holds changed.
        let (old, new) = ([0, 0, 0], [2, 0, 0]);
        let mut fresh = 0;
        let mut kept = 0;
        for x in 0..RES as u32 {
            for y in 0..RES as u32 {
                for z in 0..RES as u32 {
                    let slot = [x, y, z];
                    let is_new = slot_is_new(slot, old, new);
                    let was = cell_of_slot(slot, old);
                    let now = cell_of_slot(slot, new);
                    if is_new {
                        fresh += 1;
                        // A new cell: the one that came in, which the old window did not hold.
                        assert!(!in_window(now, old) && in_window(was, old));
                    } else {
                        kept += 1;
                        assert_eq!(was, now);
                    }
                }
            }
        }
        // Moved by 2 on one axis: two slabs of RES x RES are new.
        assert_eq!(fresh, 2 * (RES as usize).pow(2));
        assert_eq!(kept + fresh, (RES as usize).pow(3));
        // Not moved: nothing is new.
        assert!(!slot_is_new([3, 4, 5], new, new));
        // Moved by the window's width or more: everything is new.
        assert!(
            slot_is_new([3, 4, 5], [0, 0, 0], [RES, 0, 0])
                || slot_of([RES, 0, 0]) == slot_of([0, 0, 0])
        );
    }

    #[test]
    fn the_cascades_share_a_centre_and_the_finest_that_holds_a_point_serves_it() {
        let mut t = Tracker::default();
        let plan = t
            .plan(&eye_at([100.0, 2.0, -50.0]), 10, 10)
            .unwrap()
            .unwrap();
        let at = rebased([100.0, 2.0, -50.0], plan.rebase);
        for c in 0..CASCADES {
            let center = world_to_cell(at, c);
            assert_eq!(plan.origins[c], center.map(|v| v - RES / 2), "cascade {c}");
        }
        // The eye is served by cascade 0, far points by the coarser ones.
        assert_eq!(pick_cascade(at, &plan.origins).unwrap().0, 0);
        let far = [at[0] + 10.0, at[1], at[2]];
        assert_eq!(pick_cascade(far, &plan.origins).unwrap().0, 1);
        let farther = [at[0] + 20.0, at[1], at[2]];
        assert_eq!(pick_cascade(farther, &plan.origins).unwrap().0, 2);
        assert!(pick_cascade([at[0] + 500.0, at[1], at[2]], &plan.origins).is_none());
        // In the middle of cascade 0 it is all of the answer; near its edge it hands over.
        let (_, own) = pick_cascade(at, &plan.origins).unwrap();
        assert_eq!(own, 1.0);
        let edge = [
            at[0] + 8.0 - 0.5 * (EDGE_FROM + 0.5 * EDGE_SPAN),
            at[1],
            at[2],
        ];
        let (c, own) = pick_cascade(edge, &plan.origins).unwrap();
        assert_eq!(c, 0);
        assert!(own > 0.0 && own < 1.0, "{own}");
    }

    #[test]
    fn a_cut_a_lens_change_or_a_far_walk_starts_the_probes_again() {
        let mut t = Tracker::default();
        let first = t.plan(&eye_at([0.0, 1.6, 0.0]), 10, 10).unwrap().unwrap();
        assert!(first.reset && first.due == [true; CASCADES]);
        // Walking: 1.5 m in 30 frames: no reset, c0 is due every frame, c1 every second, c2 every fourth.
        let walk = t.plan(&eye_at([1.5, 1.6, 0.0]), 40, 40).unwrap().unwrap();
        assert!(!walk.reset);
        assert_eq!(walk.due, [true, true, true]);
        let next = t.plan(&eye_at([1.5, 1.6, 0.0]), 41, 41).unwrap().unwrap();
        assert_eq!(next.due, [true, false, false]);
        assert_eq!(
            t.plan(&eye_at([1.5, 1.6, 0.0]), 43, 44)
                .unwrap()
                .unwrap()
                .due,
            [true, true, true]
        );
        // A jump of 40 m in two frames is a cut.
        let cut = t.plan(&eye_at([41.5, 1.6, 0.0]), 46, 46).unwrap().unwrap();
        assert!(cut.reset);
        // A cutscene's lens is a cut, a turn of the camera is not.
        let mut lens = eye_at([41.5, 1.6, 0.0]);
        lens.fov_v_deg = 40.0;
        assert!(t.plan(&lens, 47, 47).unwrap().unwrap().reset);
        let mut turn = lens;
        turn.forward = [1.0, 0.0, 0.0];
        turn.right = [0.0, 0.0, -1.0];
        assert!(!t.plan(&turn, 48, 48).unwrap().unwrap().reset);
        // A walk of 1 km moves the rebase point (and starts again).
        let mut t = Tracker::default();
        let a = t.plan(&eye_at([0.0, 0.0, 0.0]), 1, 1).unwrap().unwrap();
        assert_eq!(a.rebase, [0, 0, 0]);
        let mut p = 0.0;
        let mut last = a;
        for i in 2..400u64 {
            p += 5.0;
            if let Some(plan) = t.plan(&eye_at([p, 0.0, 0.0]), i, i).unwrap() {
                last = plan;
            }
        }
        assert!(last.rebase[0] != 0 && last.rebase[0] % REBASE_STEP as i64 == 0);
        // The eye is always within the rebase window, so the shader's f32 keep their millimetres.
        assert!(rebased([p, 0.0, 0.0], last.rebase)[0].abs() <= REBASE_FAR + 10.0);
    }

    #[test]
    fn no_plan_without_a_world_position_or_with_a_stale_camera() {
        let mut t = Tracker::default();
        let mut rel = eye_at([0.0; 3]);
        rel.relative = true;
        assert!(t.plan(&rel, 5, 5).is_err());
        assert!(
            t.plan(&eye_at([1.0, 1.0, 1.0]), 5, 5 + MAX_CAMERA_AGE + 1)
                .is_err()
        );
        assert!(
            t.plan(&eye_at([1.0, 1.0, 1.0]), 5, 5 + MAX_CAMERA_AGE)
                .is_ok()
        );
        // A frame is planned once.
        let mut t = Tracker::default();
        assert!(t.plan(&eye_at([1.0, 1.0, 1.0]), 5, 7).unwrap().is_some());
        assert!(t.plan(&eye_at([1.0, 1.0, 1.0]), 5, 7).unwrap().is_none());
    }

    /// Samples spread over the sphere around the probe (a fibonacci set), all of radiance `l`.
    fn sphere(n: usize, l: impl Fn([f32; 3]) -> [f32; 3]) -> Vec<Seen> {
        (0..n)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
                let r = (1.0 - y * y).sqrt();
                let a = i as f32 * 2.399_963;
                let d = [r * a.cos(), y, r * a.sin()];
                (4.0 * std::f32::consts::PI / n as f32, l(d), d)
            })
            .collect()
    }

    #[test]
    fn a_probe_that_sees_one_colour_all_around_is_that_colour_with_no_direction() {
        let p = Probe::of_samples(sphere(400, |_| [0.5, 0.25, 0.125]));
        assert!((p.w - 4.0 * std::f32::consts::PI).abs() < 1e-3);
        assert_eq!(p.confidence(), 1.0);
        for c in 0..3 {
            assert!((p.mean[c] - [0.5, 0.25, 0.125][c]).abs() < 1e-5);
        }
        for n in [[0.0, 1.0, 0.0], [0.6, 0.0, 0.8], [0.0, -1.0, 0.0]] {
            let l = p.light(n, 1.2);
            for c in 0..3 {
                assert!(
                    (l[c] - [0.5, 0.25, 0.125][c]).abs() < 2e-3,
                    "{l:?} for {n:?}"
                );
            }
        }
    }

    #[test]
    fn a_probe_with_a_bright_side_lights_the_surfaces_that_face_it_more() {
        // Light from +x (red), dark elsewhere.
        let p = Probe::of_samples(sphere(2000, |d| {
            if d[0] > 0.5 {
                [4.0, 1.0, 0.5]
            } else {
                [0.1, 0.1, 0.1]
            }
        }));
        let toward = p.light([1.0, 0.0, 0.0], 1.2);
        let away = p.light([-1.0, 0.0, 0.0], 1.2);
        let side = p.light([0.0, 1.0, 0.0], 1.2);
        for c in 0..3 {
            assert!(
                toward[c] > side[c] && side[c] > away[c],
                "channel {c}: {toward:?} {side:?} {away:?}"
            );
        }
        // A surface that faces the light gets its colour (red over blue), within the clamp of the mean.
        assert!(toward[0] / toward[2] > 1.0);
        for c in 0..3 {
            assert!(toward[c] <= 2.5 * p.mean[c] + 1e-6 && away[c] >= 0.2 * p.mean[c] - 1e-6);
        }
        // direction 0 is the mean alone.
        assert_eq!(p.light([1.0, 0.0, 0.0], 0.0), p.mean);
    }

    #[test]
    fn the_moments_are_linear_in_the_radiance_and_blind_to_the_weights_scale() {
        let base = sphere(300, |d| [d[0].abs() + 0.1, d[1].abs() + 0.2, 0.3]);
        let p = Probe::of_samples(base.clone());
        let doubled = Probe::of_samples(base.iter().map(|&(w, l, d)| (w, l.map(|v| v * 2.0), d)));
        for c in 0..3 {
            assert!((doubled.mean[c] - 2.0 * p.mean[c]).abs() < 1e-5);
            for k in 0..3 {
                assert!((doubled.moment[c][k] - 2.0 * p.moment[c][k]).abs() < 1e-5);
            }
        }
        let heavy = Probe::of_samples(base.iter().map(|&(w, l, d)| (w * 3.0, l, d)));
        assert!((heavy.w - 3.0 * p.w).abs() < 1e-3);
        for c in 0..3 {
            assert!((heavy.mean[c] - p.mean[c]).abs() < 1e-5);
            assert!((heavy.omega[c] - p.omega[c]).abs() < 1e-5);
        }
        assert_eq!(Probe::of_samples(Vec::new()), Probe::default());
        // A sample of no area counts for nothing.
        let none = Probe::of_samples([(0.0, [9.0; 3], [1.0, 0.0, 0.0])]);
        assert_eq!(none, Probe::default());
    }

    #[test]
    fn merging_two_frames_is_the_probe_of_both_and_a_probe_keeps_what_the_camera_stopped_seeing() {
        let a = sphere(200, |d| [d[0].abs(), 0.3, 0.2]);
        let b = sphere(200, |d| [0.1, d[2].abs(), 0.4]);
        let (pa, pb) = (Probe::of_samples(a.clone()), Probe::of_samples(b.clone()));
        // Below the cap the merge is the probe of both frames' samples together.
        let small = |s: &[Seen]| {
            s.iter()
                .map(|&(w, l, d)| (w * 0.05, l, d))
                .collect::<Vec<_>>()
        };
        let (sa, sb) = (small(&a), small(&b));
        let m = Probe::of_samples(sa.clone()).merge(Probe::of_samples(sb.clone()));
        let t = Probe::of_samples(sa.iter().chain(sb.iter()).copied());
        assert!((m.w - t.w).abs() < 1e-4);
        for c in 0..3 {
            assert!((m.mean[c] - t.mean[c]).abs() < 1e-5);
            for k in 0..3 {
                assert!((m.moment[c][k] - t.moment[c][k]).abs() < 1e-5);
            }
        }
        // Nothing seen this frame: the probe is as it was (the light off screen stays).
        assert_eq!(pa.merge(Probe::default()), pa);
        // The weight is capped, so the probe still follows a change: the history is at most W_MAX.
        let mut p = pa;
        for _ in 0..50 {
            p = p.merge(pb);
        }
        assert!(p.w <= W_MAX + 1e-4);
        for c in 0..3 {
            assert!(
                (p.mean[c] - pb.mean[c]).abs() < 0.02,
                "{c}: {} vs {}",
                p.mean[c],
                pb.mean[c]
            );
        }
        // The first merge into an empty probe is the new one.
        assert_eq!(Probe::default().merge(pa).mean, pa.mean);
    }

    #[test]
    fn the_probe_packs_into_sixteen_floats_in_the_order_the_shader_reads() {
        let p = Probe::of_samples(sphere(64, |d| {
            [d[0].abs(), d[1].abs() + 0.1, d[2].abs() + 0.2]
        }));
        let f = p.to_floats();
        assert_eq!(Probe::from_floats(&f), p);
        assert_eq!(f[0], p.w);
        assert_eq!(&f[1..4], &p.mean);
        assert_eq!(&f[4..7], &p.omega);
        // float4 #1 is (omega, moment_r.x): the shader reads `s1.w` as the first of the red moment.
        assert_eq!(f[7], p.moment[0][0]);
        assert_eq!(&f[13..16], &p.moment[2]);
        assert_eq!(PROBE_FLOATS as u64 * 4, PROBE_BYTES);
    }

    #[test]
    fn a_nearer_bigger_sample_weighs_more_and_a_probe_inside_a_surface_is_not_infinitely_lit() {
        let cell = 0.5;
        assert!(sample_weight(0.1, 1.0, cell) > sample_weight(0.1, 4.0, cell));
        assert!(sample_weight(0.2, 1.0, cell) > sample_weight(0.1, 1.0, cell));
        // Far away it is the solid angle: area / d^2.
        let w = sample_weight(0.01, 100.0 * 100.0, cell);
        assert!((w - 0.01 / 10000.0).abs() < 1e-8);
        // At zero distance it stays finite.
        let w0 = sample_weight(0.1, 0.0, cell);
        assert!(w0.is_finite() && w0 < 1.0);
    }

    #[test]
    fn reading_the_cache_gives_the_stored_light_and_hands_over_between_cascades() {
        let origins = [[-16, -16, -16], [-16, -16, -16], [-16, -16, -16]];
        let lit = |v: [f32; 3]| {
            move |_: usize, _: [i32; 3]| Probe {
                w: 2.0,
                mean: v,
                ..Probe::default()
            }
        };
        // Every probe of every cascade holds the same light: any point reads it, with full confidence.
        let (l, conf) = read(
            [0.3, 0.2, -0.4],
            [0.0, 1.0, 0.0],
            &origins,
            1.2,
            &lit([0.4, 0.3, 0.2]),
        );
        assert!((conf - 1.0).abs() < 1e-5);
        for c in 0..3 {
            assert!((l[c] - [0.4, 0.3, 0.2][c]).abs() < 1e-5);
        }
        // Where the probes hold nothing (not seen yet) there is no confidence and no light.
        let (l, conf) = read([0.0; 3], [0.0, 1.0, 0.0], &origins, 1.2, &|_, _| {
            Probe::default()
        });
        assert_eq!((l, conf), ([0.0; 3], 0.0));
        // Outside every window: nothing.
        let (_, conf) = read(
            [900.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            &origins,
            1.2,
            &lit([1.0; 3]),
        );
        assert_eq!(conf, 0.0);
        // Half the probes are empty: the light is of the others, the confidence is the share that has seen.
        let half = |_: usize, cell: [i32; 3]| {
            if cell[0] >= 0 {
                Probe {
                    w: 2.0,
                    mean: [0.5; 3],
                    ..Probe::default()
                }
            } else {
                Probe::default()
            }
        };
        let (l, conf) = read([0.0, 0.1, 0.1], [0.0, 1.0, 0.0], &origins, 1.2, &half);
        assert!((l[0] - 0.5).abs() < 1e-5, "{l:?}");
        assert!(conf > 0.0 && conf < 1.0, "{conf}");
    }

    #[test]
    fn the_constants_hold_the_eye_the_windows_and_the_flags_where_the_shader_reads_them() {
        let mut t = Tracker::default();
        let eye = eye_at([10.25, 1.5, -3.0]);
        let plan = t.plan(&eye, 4, 4).unwrap().unwrap();
        let w = constants(&plan, &eye, 0.5, 3, true);
        assert_eq!(f32::from_bits(w[AT_GAIN]), 0.5);
        assert_eq!(w[AT_VIEW], 3);
        assert_eq!(w[AT_ON], 3);
        // A first frame starts every cascade again and updates them all.
        assert_eq!(w[AT_FLAGS], 0b0111_0111);
        assert_eq!(f32::from_bits(w[AT_EYE]), 10.25);
        assert_eq!(f32::from_bits(w[AT_EYE + 2]), -3.0);
        assert_eq!(f32::from_bits(w[AT_FWD + 2]), 1.0);
        assert_eq!(f32::from_bits(w[AT_RIGHT]), 1.0);
        assert_eq!(f32::from_bits(w[AT_UP + 1]), 1.0);
        assert_eq!(f32::from_bits(w[AT_TAN_Y]), 0.5625);
        assert_eq!(f32::from_bits(w[AT_DEPTH_B]), 0.1);
        for c in 0..CASCADES {
            for k in 0..3 {
                assert_eq!(w[AT_ORIGINS + 4 * c + k] as i32, plan.origins[c][k]);
            }
        }
        // Not read (gain 0, no view): bit 1 of the on word is clear, the cache is still updated.
        assert_eq!(constants(&plan, &eye, 0.0, 0, false)[AT_ON], 1);
        // The 52 dwords of the whole block: the stand-in's 18 and these.
        assert_eq!(18 + WORDS, 52);
        assert_eq!(CASCADE_DWORD, 23);
        assert!(AT_ORIGINS + 4 * CASCADES == WORDS - 0);
    }

    #[test]
    fn how_far_a_window_moved_is_packed_in_three_signed_bytes() {
        for m in [[0, 0, 0], [2, -3, 5], [-127, 127, -1], [1, 1, 1]] {
            assert_eq!(unpack_moved(pack_moved(m)), m);
        }
        // More than a byte: held at the edge (the constants say "start again" for a move of the window's width).
        assert_eq!(unpack_moved(pack_moved([300, -300, 0])), [127, -127, 0]);
        let mut t = Tracker::default();
        let e = eye_at([0.0, 0.0, 0.0]);
        t.plan(&e, 1, 1).unwrap();
        let near = eye_at([RES as f64 * 0.5 * 0.5 + 1.0, 0.0, 0.0]);
        let plan = t.plan(&near, 2, 2).unwrap().unwrap();
        assert!(!plan.reset);
        assert!(plan.moved[0][0] > 0, "{:?}", plan.moved);
        let w = constants(&plan, &near, 0.0, 0, false);
        assert_eq!(unpack_moved(w[AT_ORIGINS + 3])[0], plan.moved[0][0]);
    }

    /// The shader places a texel in the world from the depth and the camera as `eye + z (fwd + x tan_x right + y tan_y
    /// up)`, `z = b / (d - a)`: with the camera the probe reads from a made-up view-projection (reversed depth,
    /// infinite far plane, a camera far from the origin and looking up and aside) that is the point it was made from.
    #[test]
    fn the_shaders_depth_and_camera_put_a_texel_back_where_it_was() {
        use crate::camera::{M4, decompose, mul};
        for (reversed, far) in [(true, f64::INFINITY), (true, 2000.0), (false, 2000.0)] {
            let (near_p, aspect, fov) = (0.1f64, 16.0 / 9.0, 55.0f64);
            let sy = 1.0 / (fov.to_radians() / 2.0).tan();
            let sx = sy / aspect;
            let (a, b) = match (reversed, far.is_infinite()) {
                (true, true) => (0.0, near_p),
                (true, false) => (-near_p / (far - near_p), near_p * far / (far - near_p)),
                _ => (far / (far - near_p), far * near_p / (near_p - far)),
            };
            let proj: M4 = [
                [sx, 0.0, 0.0, 0.0],
                [0.0, sy, 0.0, 0.0],
                [0.0, 0.0, a, b],
                [0.0, 0.0, 1.0, 0.0],
            ];
            let (yaw, pitch) = (0.7f64, 0.3f64);
            let f = [
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            ];
            let cross = |p: [f64; 3], q: [f64; 3]| {
                [
                    p[1] * q[2] - p[2] * q[1],
                    p[2] * q[0] - p[0] * q[2],
                    p[0] * q[1] - p[1] * q[0],
                ]
            };
            let r = cross([0.0, 1.0, 0.0], f);
            let rl = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let r = r.map(|v| v / rl);
            let u = cross(f, r);
            let pos = [1203.5, 12.25, -8800.75];
            let mut view: M4 = [[0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];
            for (i, row) in [r, u, f].iter().enumerate() {
                view[i][..3].copy_from_slice(row);
                view[i][3] = -(row[0] * pos[0] + row[1] * pos[1] + row[2] * pos[2]);
            }
            let vp = mul(&proj, &view);
            let cam = decompose(&vp).expect("a camera");
            let eye = Eye::from(&cam);
            assert!(!eye.relative);
            let world = [
                pos[0] + 3.0 * f[0] + 1.5 * r[0] - 0.4 * u[0],
                pos[1] + 3.0 * f[1] + 1.5 * r[1] - 0.4 * u[1],
                pos[2] + 3.0 * f[2] + 1.5 * r[2] - 0.4 * u[2],
            ];
            let clip: Vec<f64> = (0..4)
                .map(|row| {
                    vp[row][0] * world[0]
                        + vp[row][1] * world[1]
                        + vp[row][2] * world[2]
                        + vp[row][3]
                })
                .collect();
            let (nx, ny, d) = (clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]);
            let z = eye.depth_b / (d - eye.depth_a);
            let back: Vec<f64> = (0..3)
                .map(|k| {
                    eye.pos[k]
                        + z * (eye.forward[k]
                            + nx * eye.tan_x * eye.right[k]
                            + ny * eye.tan_y * eye.up[k])
                })
                .collect();
            for k in 0..3 {
                assert!(
                    (back[k] - world[k]).abs() < 2e-3,
                    "reversed={reversed} far={far} axis {k}: {} vs {}",
                    back[k],
                    world[k]
                );
            }
            // The shader's constants carry the same, rebased so that f32 holds it.
            let mut t = Tracker::default();
            let plan = t.plan(&eye, 1, 1).unwrap().unwrap();
            let w = constants(&plan, &eye, 0.0, 0, false);
            let rel = rebased(world, plan.rebase);
            let e = [
                f32::from_bits(w[AT_EYE]),
                f32::from_bits(w[AT_EYE + 1]),
                f32::from_bits(w[AT_EYE + 2]),
            ];
            let (b32, a32) = (f32::from_bits(w[AT_DEPTH_B]), f32::from_bits(w[AT_DEPTH_A]));
            let z32 = b32 / (d as f32 - a32);
            for k in 0..3 {
                let fw = f32::from_bits(w[AT_FWD + k]);
                let rt = f32::from_bits(w[AT_RIGHT + k]);
                let up = f32::from_bits(w[AT_UP + k]);
                let got = e[k]
                    + z32
                        * (fw
                            + nx as f32 * f32::from_bits(w[AT_TAN_X]) * rt
                            + ny as f32 * f32::from_bits(w[AT_TAN_Y]) * up);
                assert!(
                    (f64::from(got) - rel[k]).abs() < 0.02,
                    "f32 axis {k}: {got} vs {}",
                    rel[k]
                );
            }
        }
    }

    /// The numbers the HLSL has as `#define`s are the ones this file has.
    #[test]
    fn the_shader_has_the_numbers_of_the_model() {
        let hlsl = include_str!("lightcache.hlsl");
        let define = |name: &str| -> f64 {
            let tag = format!("#define {name} ");
            let line = hlsl
                .lines()
                .find(|l| l.starts_with(&tag))
                .unwrap_or_else(|| panic!("no #define {name}"));
            line[tag.len()..]
                .split_whitespace()
                .next()
                .unwrap()
                .parse()
                .unwrap()
        };
        assert_eq!(define("LC_N"), f64::from(RES));
        assert_eq!(define("LC_NC"), CASCADES as f64);
        assert_eq!(define("LC_BASE"), BASE_CELL);
        assert_eq!(define("LC_W_FULL"), f64::from(W_FULL));
        assert_eq!(define("LC_W_MAX"), f64::from(W_MAX));
        assert_eq!(define("LC_CAP"), f64::from(CAP));
        assert_eq!(define("LC_BIAS"), f64::from(NORMAL_BIAS));
        assert_eq!(define("LC_EDGE_FROM"), EDGE_FROM);
        assert_eq!(define("LC_EDGE_SPAN"), EDGE_SPAN);
        // The softening of the gather and the radius of the weights.
        assert!(hlsl.contains("0.36 * s * s + 4.0 * a.w"));
        assert_eq!(softening(1.0, 2.0), 0.36 * 4.0 + 4.0);
        // Ten bytes of the shader's unpacking order: the red moment's first value rides in the w of the second float4.
        assert!(hlsl.contains(
            "float3 mr = float3(s1.w, s2.x, s2.y), mg = float3(s2.z, s2.w, s3.x), mb = s3.yzw;"
        ));
        // The probes are gathered in groups of 64 samples: the cells are a multiple of it.
        assert_eq!(SAMPLES % 64, 0);
        assert!(hlsl.contains("numthreads(4, 4, 4)") && RES % 4 == 0);
        // The cascade base of the shader.
        assert!(hlsl.contains("2 * CELLS + c * LC_PROBES * 4"));
    }

    #[test]
    fn the_budget_is_small_and_the_layout_adds_up() {
        // Placed samples, then three cascades of RES^3 probes of 64 bytes.
        assert_eq!(buffer_bytes(), 2304 * 32 + 3 * 32768 * 64);
        assert!(buffer_bytes() < 8 << 20);
        assert_eq!(cascade_base(0), 2 * 2304);
        assert_eq!(cascade_base(1) - cascade_base(0), 32768 * 4);
        assert!(due(0, 7) && !due(1, 7) && due(1, 8) && !due(2, 6) && due(2, 8));
        assert_eq!(parse_gain(None), 0.0);
        assert_eq!(parse_gain(Some("0.5")), 0.5);
        assert_eq!(parse_gain(Some("9")), 0.0);
        assert_eq!(parse_gain(Some("x")), 0.0);
        assert_eq!(parse_view(Some("4")), 4);
        assert_eq!(parse_view(Some("5")), 0);
        assert_eq!(parse_view(None), 0);
    }
}

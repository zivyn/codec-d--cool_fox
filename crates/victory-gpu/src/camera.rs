//! CAM1: the matrix-shape detector for the title's per-frame camera constants.
//!
//! The title's view constants (view, projection, view-projection, their inverses, the previous frame's) are
//! not named anywhere we can read, so the constant buffer that holds them is found by shape: a run of
//! 16 floats at a 16-byte boundary that is a camera. This part has no device and no title memory: it takes the
//! bytes of one constant buffer and says what cameras it holds, so that it is tested with made-up buffers.
//!
//! What a camera looks like (column-vector form, `clip = M * point`; the buffer may store the matrix as it is
//! or transposed, both are tried):
//! - **view-projection** `W = P V`: its last row is `(f, c)` with `f` the camera's forward direction as a unit
//!   vector (the clip `w` is the distance along it), its first two rows are `sx * right + jx * f` and
//!   `sy * up + jy * f` (right and up unit and orthogonal; `jx`, `jy` the jitter, in NDC), and its third row is
//!   `A * lastrow + (0, 0, 0, B)` (the depth is `A + B / w`). From that: the position (the point where x, y
//!   and w all vanish), the vertical field of view (`2 atan(1 / sy)`), the aspect (`sy / sx`: 16:9 for the
//!   main view), and the near and far planes (where the depth is 0 and 1, either order for a reversed depth).
//!   Nothing else in a title's memory has all of those at once.
//! - **projection** `P` alone: the same with the camera at the origin looking along z; a **view** `V` alone:
//!   a rigid transform (last row `(0, 0, 0, 1)`, orthonormal 3x3). A projection in the buffer with a rigid
//!   matrix beside it is composed into `P V` (a buffer that keeps them apart).
//! - the inverse of a matrix in the buffer, and a second view-projection that is close to the first (last
//!   frame's), each add to the confidence.
//!
//! The confidence is a score of 0 to 100 (see [`score`]); the host adds how many draws bound the buffer.

#![allow(dead_code)]

use std::collections::HashMap;

/// A 4x4 matrix in column-vector form: `m[row][column]`.
pub(crate) type M4 = [[f64; 4]; 4];

pub(crate) const IDENTITY: M4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

const WIDESCREEN: f64 = 16.0 / 9.0;

/// Bytes of a constant buffer scanned at most.
pub(crate) const MAX_SCAN_BYTES: usize = 16384;

pub(crate) fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [[0.0; 4]; 4];
    for (r, row) in o.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    o
}

/// The inverse by Gauss-Jordan elimination with partial pivoting, or `None` for a singular matrix.
pub(crate) fn inverse(m: &M4) -> Option<M4> {
    let mut a = *m;
    let mut inv = IDENTITY;
    for col in 0..4 {
        let pivot = (col..4).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let d = a[col][col];
        for k in 0..4 {
            a[col][k] /= d;
            inv[col][k] /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for k in 0..4 {
                        let (ak, ik) = (a[col][k], inv[col][k]);
                        a[r][k] -= f * ak;
                        inv[r][k] -= f * ik;
                    }
                }
            }
        }
    }
    Some(inv)
}

fn max_abs(m: &M4) -> f64 {
    m.iter().flatten().fold(0.0, |a: f64, v| a.max(v.abs()))
}

/// Whether `a * b` is the identity, within what 32-bit floats of that size can give.
fn inverse_pair(a: &M4, b: &M4) -> bool {
    let tol = 1e-4 + 5e-6 * max_abs(a) * max_abs(b);
    let p = mul(a, b);
    (0..4).all(|r| (0..4).all(|c| (p[r][c] - IDENTITY[r][c]).abs() <= tol))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn xyz(row: &[f64; 4]) -> [f64; 3] {
    [row[0], row[1], row[2]]
}

/// Solves `rows * x = rhs` (Cramer), or `None` when the rows are dependent.
fn solve3(rows: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(rows);
    if d.abs() < 1e-9 {
        return None;
    }
    let mut x = [0.0; 3];
    for (k, v) in x.iter_mut().enumerate() {
        let mut m = rows;
        for (r, row) in m.iter_mut().enumerate() {
            row[k] = rhs[r];
        }
        *v = det(m) / d;
    }
    Some(x)
}

/// A camera as a view-projection holds it.
#[derive(Debug, Clone)]
pub(crate) struct Camera {
    /// World position of the eye.
    pub(crate) pos: [f64; 3],
    pub(crate) forward: [f64; 3],
    pub(crate) right: [f64; 3],
    pub(crate) up: [f64; 3],
    /// The scales of x and y (`1 / tan(half fov)`; x carries the aspect).
    pub(crate) sx: f64,
    pub(crate) sy: f64,
    pub(crate) fov_v_deg: f64,
    pub(crate) fov_h_deg: f64,
    /// Width over height of the view.
    pub(crate) aspect: f64,
    /// Depth is `depth_a + depth_b / w`.
    pub(crate) depth_a: f64,
    pub(crate) depth_b: f64,
    /// The planes, if the depth coefficients give two positive distances (`far` is infinite for an infinite far plane).
    pub(crate) near: f64,
    pub(crate) far: f64,
    pub(crate) planes_ok: bool,
    /// Depth 1 at the near plane.
    pub(crate) reversed: bool,
    /// The projection's offset in NDC (x, y): the temporal jitter.
    pub(crate) jitter: [f64; 2],
    /// The matrix itself, in column-vector form.
    pub(crate) view_proj: M4,
    /// A second view-projection of this buffer close to this one (the previous frame's), if found.
    pub(crate) prev_view_proj: Option<M4>,
}

impl Camera {
    /// The camera is at the origin looking down an axis with no rotation: a projection alone.
    pub(crate) fn pure_projection(&self) -> bool {
        norm(self.pos) < 1e-6
            && self.forward[0].abs() < 1e-6
            && self.forward[1].abs() < 1e-6
            && self.right[1].abs() < 1e-6
            && self.right[2].abs() < 1e-6
            && self.up[0].abs() < 1e-6
            && self.up[2].abs() < 1e-6
    }

    /// The position is (nearly) zero: the title renders relative to the camera, the position is elsewhere.
    pub(crate) fn relative(&self) -> bool {
        norm(self.pos) < 1e-3
    }

    fn aspect_16_9(&self) -> bool {
        (self.aspect / WIDESCREEN - 1.0).abs() < 0.02
    }

    fn planes_plausible(&self) -> bool {
        self.planes_ok
            && (0.005..=20.0).contains(&self.near)
            && (self.far.is_infinite() || self.far > self.near * 5.0)
    }
}

/// The near and far plane (and whether depth 1 is the near plane) for `depth = a + b / w`.
fn planes(a: f64, b: f64) -> Option<(f64, f64, bool)> {
    if a.abs() < 1e-6 {
        // Reversed depth with the far plane at infinity: depth 1 at b, 0 at infinity.
        return (b > 0.0).then_some((b, f64::INFINITY, true));
    }
    let at_zero = -b / a;
    let d = 1.0 - a;
    let at_one = if d.abs() < 1e-6 { f64::INFINITY } else { b / d };
    if !(at_zero > 0.0 && at_zero.is_finite()) || !(at_one > 0.0) {
        return None;
    }
    Some((at_zero.min(at_one), at_zero.max(at_one), at_zero > at_one))
}

/// Reads `m` as a view-projection (a projection with a rigid view, jitter allowed), or `None`.
pub(crate) fn decompose(m: &M4) -> Option<Camera> {
    let f_raw = xyz(&m[3]);
    let n3 = norm(f_raw);
    if (n3 - 1.0).abs() > 2e-3 {
        return None;
    }
    let forward = scale(f_raw, 1.0 / n3);
    let j0 = dot(xyz(&m[0]), forward);
    let j1 = dot(xyz(&m[1]), forward);
    if j0.abs() > 0.1 || j1.abs() > 0.1 {
        return None;
    }
    let r0 = sub(xyz(&m[0]), scale(forward, j0));
    let r1 = sub(xyz(&m[1]), scale(forward, j1));
    let (sx, sy) = (norm(r0), norm(r1));
    if !(0.05..=20.0).contains(&sx) || !(0.05..=20.0).contains(&sy) {
        return None;
    }
    let right = scale(r0, 1.0 / sx);
    let up = scale(r1, 1.0 / sy);
    if dot(right, up).abs() > 3e-3 {
        return None;
    }
    let a = dot(xyz(&m[2]), forward);
    if norm(sub(xyz(&m[2]), scale(forward, a))) > 3e-3 {
        return None;
    }
    let b = m[2][3] - a * m[3][3];
    let pos = solve3(
        [xyz(&m[0]), xyz(&m[1]), xyz(&m[3])],
        [-m[0][3], -m[1][3], -m[3][3]],
    )?;
    if pos.iter().any(|v| !v.is_finite() || v.abs() > 1e7) {
        return None;
    }
    // A swizzle of the axes at the origin (a permutation matrix) is not a camera; a bare projection looks along z.
    if norm(pos) < 1e-6 && forward[2].abs() < 0.5 && forward.iter().any(|v| v.abs() > 0.999_999) {
        return None;
    }
    let (near, far, reversed, planes_ok) = match planes(a, b) {
        Some((n, f, r)) => (n, f, r, true),
        None => (0.0, 0.0, false, false),
    };
    Some(Camera {
        pos,
        forward,
        right,
        up,
        sx,
        sy,
        fov_v_deg: 2.0 * (1.0 / sy).atan().to_degrees(),
        fov_h_deg: 2.0 * (1.0 / sx).atan().to_degrees(),
        aspect: sy / sx,
        depth_a: a,
        depth_b: b,
        near,
        far,
        planes_ok,
        reversed,
        jitter: [j0, j1],
        view_proj: *m,
        prev_view_proj: None,
    })
}

/// A rigid transform (a view, or a camera's world matrix): rows of the 3x3 and the translation.
#[derive(Debug, Clone)]
pub(crate) struct Rigid {
    pub(crate) rows: [[f64; 3]; 3],
    pub(crate) t: [f64; 3],
}

impl Rigid {
    /// The eye's position if this is a view matrix (`-R^T t`).
    pub(crate) fn eye_if_view(&self) -> [f64; 3] {
        let mut p = [0.0; 3];
        for (k, v) in p.iter_mut().enumerate() {
            *v = -(0..3).map(|i| self.rows[i][k] * self.t[i]).sum::<f64>();
        }
        p
    }
}

pub(crate) fn rigid(m: &M4) -> Option<Rigid> {
    if m[3][0].abs() > 1e-4
        || m[3][1].abs() > 1e-4
        || m[3][2].abs() > 1e-4
        || (m[3][3] - 1.0).abs() > 1e-4
    {
        return None;
    }
    let rows = [xyz(&m[0]), xyz(&m[1]), xyz(&m[2])];
    for i in 0..3 {
        if (norm(rows[i]) - 1.0).abs() > 2e-3 {
            return None;
        }
        for j in i + 1..3 {
            if dot(rows[i], rows[j]).abs() > 2e-3 {
                return None;
            }
        }
    }
    let t = [m[0][3], m[1][3], m[2][3]];
    let is_identity = norm(t) < 1e-6
        && (0..3).all(|i| (0..3).all(|j| (rows[i][j] - IDENTITY[i][j]).abs() < 1e-6));
    (!is_identity).then_some(Rigid { rows, t })
}

/// The camera's frame as a shader that turns a screen point into a world ray reads it: three registers holding
/// the matrix `[A B C]` (the ray through NDC `(x, y)` is `A x + B y + C`), with `A` the right axis over
/// `sx`, `B` the up axis over `sy` and `C` the forward axis, a unit vector. The screen-probe passes of the title's
/// indirect light read such a block; it has the camera's turn, field of view and aspect, and no position.
#[derive(Debug, Clone)]
pub(crate) struct RayBasis {
    pub(crate) right: [f64; 3],
    pub(crate) up: [f64; 3],
    pub(crate) forward: [f64; 3],
    pub(crate) fov_v_deg: f64,
    pub(crate) fov_h_deg: f64,
    /// Width over height.
    pub(crate) aspect: f64,
}

/// Reads three registers (`regs[i]` the floats of register i; `columns`: the registers are `A`, `B`, `C`
/// themselves, else they are the rows of `[A B C]`) as a ray basis, or `None`.
fn ray_basis(regs: &[[f64; 4]; 3], columns: bool) -> Option<RayBasis> {
    let col = |k: usize| -> [f64; 3] {
        if columns {
            [regs[k][0], regs[k][1], regs[k][2]]
        } else {
            [regs[0][k], regs[1][k], regs[2][k]]
        }
    };
    let (a, b, c) = (col(0), col(1), col(2));
    let (na, nb, nc) = (norm(a), norm(b), norm(c));
    if (nc - 1.0).abs() > 2e-3 || !(0.05..=10.0).contains(&na) || !(0.05..=10.0).contains(&nb) {
        return None;
    }
    // (A rotation is three unit vectors: not a screen. The screen is wider than it is tall, or the other way.)
    let ratio = na.max(nb) / na.min(nb);
    if !(1.2..=2.6).contains(&ratio) {
        return None;
    }
    if dot(a, b).abs() > 3e-3 * na * nb
        || dot(a, c).abs() > 3e-3 * na
        || dot(b, c).abs() > 3e-3 * nb
    {
        return None;
    }
    // The longer axis is the horizontal one (`tan` of the half angle is larger across the wider side).
    let (wide, narrow, nw, nn) = if na >= nb {
        (a, b, na, nb)
    } else {
        (b, a, nb, na)
    };
    Some(RayBasis {
        right: scale(wide, 1.0 / nw),
        up: scale(narrow, 1.0 / nn),
        forward: c,
        fov_v_deg: 2.0 * nn.atan().to_degrees(),
        fov_h_deg: 2.0 * nw.atan().to_degrees(),
        aspect: nw / nn,
    })
}

/// What a buffer's run of 16 floats made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    /// A view-projection matrix (the full camera).
    ViewProj,
    /// A projection and a rigid matrix kept apart in the buffer, composed.
    Composed,
    /// A projection alone: the view is elsewhere.
    ProjOnly,
    /// A rigid matrix and no projection beside it.
    ViewOnly,
    /// Three registers that map a point of the screen to a ray in the world: [`RayBasis`].
    RayBasis,
}

#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub(crate) kind: Kind,
    /// Byte offset of the matrix (of the projection, for a composed one).
    pub(crate) offset: usize,
    /// Byte offset of the rigid matrix of a composed one, and of a view-only one.
    pub(crate) view_offset: Option<usize>,
    /// The buffer stores the matrix transposed (column-major: registers are columns).
    pub(crate) transposed: bool,
    pub(crate) camera: Option<Camera>,
    /// A view-only candidate: the eye if it is a view, and the eye if it is the camera's world matrix.
    pub(crate) eye_as_view: Option<[f64; 3]>,
    pub(crate) eye_as_world: Option<[f64; 3]>,
    /// A ray basis candidate: what its registers say of the camera (no position).
    pub(crate) basis: Option<RayBasis>,
    /// The inverse of the matrix is in the buffer too.
    pub(crate) inverse: bool,
    /// A second, close view-projection (the previous frame's) is in the buffer too.
    pub(crate) prev: bool,
    pub(crate) score: u32,
}

/// Points of the confidence (the host adds up to 10 for the draws that bound the buffer and up to 10 for the
/// camera being stable and moving plausibly between samples).
pub(crate) mod points {
    pub(crate) const ASPECT_16_9: u32 = 40;
    pub(crate) const ASPECT_OTHER: u32 = 8;
    pub(crate) const PLANES: u32 = 5;
    /// A ray basis has the turn, the field of view and the aspect, and no position nor planes.
    pub(crate) const FRAME_ONLY: u32 = 5;
    pub(crate) const SEPARATE: u32 = 15;
    pub(crate) const INVERSE: u32 = 10;
    pub(crate) const PREV: u32 = 10;
    pub(crate) const POSITION: u32 = 10;
    pub(crate) const POSITION_RELATIVE: u32 = 4;
    pub(crate) const JITTER: u32 = 5;
    pub(crate) const BINDS_MANY: u32 = 10;
    pub(crate) const BINDS_SOME: u32 = 5;
    pub(crate) const STABLE: u32 = 7;
    pub(crate) const PLAUSIBLE_STEP: u32 = 3;
    /// A rigid matrix alone never passes this.
    pub(crate) const VIEW_ONLY_CAP: u32 = 25;
}

/// The static part of the confidence of a candidate, 0 to 100 (`binds` is how many draws and dispatches of the
/// sampled frame bound the buffer).
pub(crate) fn score(c: &Candidate, binds: u32) -> u32 {
    use points::*;
    let mut s = 0;
    if let Some(cam) = &c.camera {
        if !(15.0..=120.0).contains(&cam.fov_v_deg) {
            return 0;
        }
        if cam.aspect_16_9() {
            s += ASPECT_16_9;
        } else if (0.5..=3.0).contains(&cam.aspect) {
            s += ASPECT_OTHER;
        }
        if cam.planes_plausible() {
            s += PLANES;
        }
        if c.kind == Kind::Composed {
            s += SEPARATE;
        }
        if c.kind != Kind::ProjOnly {
            s += if cam.relative() {
                POSITION_RELATIVE
            } else {
                POSITION
            };
        }
        if cam.jitter[0].abs().max(cam.jitter[1].abs()) > 1e-7
            && cam.jitter[0].abs().max(cam.jitter[1].abs()) < 0.02
        {
            s += JITTER;
        }
    } else if let Some(b) = &c.basis {
        if !(15.0..=120.0).contains(&b.fov_v_deg) {
            return 0;
        }
        s += if (b.aspect / WIDESCREEN - 1.0).abs() < 0.02 {
            ASPECT_16_9
        } else {
            ASPECT_OTHER
        };
        s += FRAME_ONLY;
    } else {
        s += 10;
    }
    if c.inverse {
        s += INVERSE;
    }
    if c.prev {
        s += PREV;
    }
    s += if binds >= 16 {
        BINDS_MANY
    } else if binds >= 4 {
        BINDS_SOME
    } else {
        0
    };
    if c.kind == Kind::ViewOnly {
        s = s.min(VIEW_ONLY_CAP);
    }
    s.min(100)
}

/// How a camera moved between two samples of the same candidate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Delta {
    pub(crate) frames: u64,
    pub(crate) dpos: f64,
    pub(crate) dfwd_deg: f64,
    pub(crate) dfov_deg: f64,
    pub(crate) daspect: f64,
}

/// Up to 10 points for a camera that kept its field of view and aspect and moved a plausible distance.
pub(crate) fn temporal_bonus(d: &Delta) -> u32 {
    let mut s = 0;
    if d.dfov_deg.abs() < 0.05 && d.daspect.abs() < 0.005 {
        s += points::STABLE;
    }
    // (A run of 30 fps frames: even a sprint or a car is under 3 m a frame.)
    if d.dpos.is_finite() && d.dpos / (d.frames.max(1) as f64) < 3.0 {
        s += points::PLAUSIBLE_STEP;
    }
    s
}

/// The last sample of each candidate (by kind, offset in the buffer and buffer size), for [`Delta`].
#[derive(Default)]
pub(crate) struct Tracker {
    last: HashMap<(Kind, usize, usize), (u64, Camera)>,
}

impl Tracker {
    pub(crate) fn update(
        &mut self,
        key: (Kind, usize, usize),
        frame: u64,
        cam: &Camera,
    ) -> Option<Delta> {
        let old = self.last.insert(key, (frame, cam.clone()));
        let (then, was) = old?;
        let cos = dot(was.forward, cam.forward).clamp(-1.0, 1.0);
        Some(Delta {
            frames: frame.saturating_sub(then),
            dpos: norm(sub(cam.pos, was.pos)),
            dfwd_deg: cos.acos().to_degrees(),
            dfov_deg: cam.fov_v_deg - was.fov_v_deg,
            daspect: cam.aspect - was.aspect,
        })
    }
}

impl Camera {
    /// What a ray basis says of a camera (no position: the origin), for the tracker.
    fn from_basis(b: &RayBasis) -> Camera {
        Camera {
            pos: [0.0; 3],
            forward: b.forward,
            right: b.right,
            up: b.up,
            sx: 1.0 / (b.fov_h_deg.to_radians() / 2.0).tan(),
            sy: 1.0 / (b.fov_v_deg.to_radians() / 2.0).tan(),
            fov_v_deg: b.fov_v_deg,
            fov_h_deg: b.fov_h_deg,
            aspect: b.aspect,
            depth_a: 0.0,
            depth_b: 0.0,
            near: 0.0,
            far: 0.0,
            planes_ok: false,
            reversed: false,
            jitter: [0.0; 2],
            view_proj: IDENTITY,
            prev_view_proj: None,
        }
    }
}

impl Candidate {
    /// The camera this candidate says, for [`Tracker`] (a ray basis has the turn and the lens, not the place).
    pub(crate) fn tracked_camera(&self) -> Option<Camera> {
        self.camera
            .clone()
            .or_else(|| self.basis.as_ref().map(Camera::from_basis))
    }
}

fn words_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The 16 floats at word `at` as a matrix (`transposed`: register i holds column i).
fn load(words: &[f32], at: usize, transposed: bool) -> Option<M4> {
    let w = words.get(at..at + 16)?;
    let mut m = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let v = f64::from(if transposed {
                w[4 * c + r]
            } else {
                w[4 * r + c]
            });
            if !v.is_finite() || v.abs() > 1e7 {
                return None;
            }
            m[r][c] = v;
        }
    }
    (max_abs(&m) > 1e-6).then_some(m)
}

/// A second camera close to `cam` (same field of view, forward within 30 degrees, position within 50 m).
fn near_camera(cam: &Camera, other: &Camera) -> bool {
    dot(cam.forward, other.forward) > 0.866
        && (other.sy / cam.sy - 1.0).abs() < 0.05
        && (other.sx / cam.sx - 1.0).abs() < 0.05
        && norm(sub(cam.pos, other.pos)) < 50.0
}

/// Every camera the `bytes` of one constant buffer hold (at most [`MAX_SCAN_BYTES`]), best score first.
pub(crate) fn scan(bytes: &[u8], binds: u32) -> Vec<Candidate> {
    let words = words_of(&bytes[..bytes.len().min(MAX_SCAN_BYTES)]);
    let mut out: Vec<Candidate> = Vec::new();
    for transposed in [false, true] {
        let mut mats: Vec<(usize, M4)> = Vec::new();
        let mut decs: Vec<(usize, Camera)> = Vec::new();
        let mut rigids: Vec<(usize, M4, Rigid)> = Vec::new();
        for at in (0..words.len().saturating_sub(15)).step_by(4) {
            let Some(m) = load(&words, at, transposed) else {
                continue;
            };
            if let Some(cam) = decompose(&m) {
                decs.push((at, cam));
            } else if let Some(r) = rigid(&m) {
                rigids.push((at, m, r));
            }
            mats.push((at, m));
        }
        // Three registers that map a screen point to a world ray.
        for at in (0..words.len().saturating_sub(11)).step_by(4) {
            let reg = |i: usize| -> [f64; 4] {
                let w = &words[at + 4 * i..at + 4 * i + 4];
                [
                    f64::from(w[0]),
                    f64::from(w[1]),
                    f64::from(w[2]),
                    f64::from(w[3]),
                ]
            };
            let regs = [reg(0), reg(1), reg(2)];
            if regs
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 1e7)
            {
                continue;
            }
            if let Some(basis) = ray_basis(&regs, transposed) {
                out.push(Candidate {
                    kind: Kind::RayBasis,
                    offset: at * 4,
                    view_offset: None,
                    transposed,
                    camera: None,
                    eye_as_view: None,
                    eye_as_world: None,
                    basis: Some(basis),
                    inverse: false,
                    prev: false,
                    score: 0,
                });
            }
        }
        // A matrix of this buffer whose product with `w` is the identity, away from the matrix itself.
        let has_inverse = |at: usize, w: &M4| {
            mats.iter()
                .any(|(o, g)| o.abs_diff(at) >= 16 && max_abs(g) > 1e-3 && inverse_pair(w, g))
        };
        let mut found: Vec<Candidate> = Vec::new();
        for (at, cam) in &decs {
            let kind = if cam.pure_projection() {
                Kind::ProjOnly
            } else {
                Kind::ViewProj
            };
            let inverse = has_inverse(*at, &cam.view_proj);
            found.push(Candidate {
                kind,
                offset: *at * 4,
                view_offset: None,
                transposed,
                camera: Some(cam.clone()),
                eye_as_view: None,
                eye_as_world: None,
                basis: None,
                inverse,
                prev: false,
                score: 0,
            });
            if kind == Kind::ProjOnly {
                for (vat, vm, v) in &rigids {
                    if vat.abs_diff(*at) < 16 {
                        continue;
                    }
                    let w = mul(&cam.view_proj, vm);
                    let Some(composed) = decompose(&w) else {
                        continue;
                    };
                    let inverse = has_inverse(*at, &w)
                        || rigids
                            .iter()
                            .any(|(o, other, _)| o != vat && inverse_pair(vm, other));
                    found.push(Candidate {
                        kind: Kind::Composed,
                        offset: *at * 4,
                        view_offset: Some(*vat * 4),
                        transposed,
                        camera: Some(composed),
                        eye_as_view: Some(v.eye_if_view()),
                        eye_as_world: Some(v.t),
                        basis: None,
                        inverse,
                        prev: false,
                        score: 0,
                    });
                }
            }
        }
        if decs.is_empty() {
            // A rigid matrix and no projection beside it: only a hint.
            for (vat, vm, v) in rigids.iter().take(4) {
                let inverse = rigids
                    .iter()
                    .any(|(o, other, _)| o != vat && inverse_pair(vm, other));
                found.push(Candidate {
                    kind: Kind::ViewOnly,
                    offset: *vat * 4,
                    view_offset: Some(*vat * 4),
                    transposed,
                    camera: None,
                    eye_as_view: Some(v.eye_if_view()),
                    eye_as_world: Some(v.t),
                    basis: None,
                    inverse,
                    prev: false,
                    score: 0,
                });
            }
        }
        // The previous frame's: another full camera, close to this one.
        let snapshot: Vec<(Kind, usize, Option<usize>, Camera)> = found
            .iter()
            .filter(|c| matches!(c.kind, Kind::ViewProj | Kind::Composed))
            .filter_map(|c| {
                c.camera
                    .clone()
                    .map(|cam| (c.kind, c.offset, c.view_offset, cam))
            })
            .collect();
        for c in found
            .iter_mut()
            .filter(|c| matches!(c.kind, Kind::ViewProj | Kind::Composed))
        {
            let Some(cam) = c.camera.as_mut() else {
                continue;
            };
            for (kind, offset, view_offset, other) in &snapshot {
                let same_matrices =
                    *offset == c.offset && *view_offset == c.view_offset && *kind == c.kind;
                // (The view and the inverse of the view compose with one projection into two cameras: not each other's past.)
                let shares_projection =
                    *kind == Kind::Composed && c.kind == Kind::Composed && *offset == c.offset;
                if same_matrices
                    || shares_projection
                    || (*kind == Kind::ViewProj
                        && c.kind == Kind::ViewProj
                        && offset.abs_diff(c.offset) < 64)
                {
                    continue;
                }
                if near_camera(cam, other) {
                    cam.prev_view_proj = Some(other.view_proj);
                    c.prev = true;
                    break;
                }
            }
        }
        out.extend(found);
    }
    for c in &mut out {
        c.score = score(c, binds);
    }
    out.sort_by(|a, b| b.score.cmp(&a.score).then(a.offset.cmp(&b.offset)));
    // One per matrix: the better layout wins.
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert((c.kind, c.offset, c.view_offset)));
    out
}

/// Register-aligned float triples of `bytes` that could be a world position (2 m to 1,000 km from the origin,
/// finite), outside the 64-byte runs `skip` names, nearest to byte offset `around` first: where a title that
/// renders relative to the camera, or hands the shaders a ray basis, keeps the eye's position. Up to `max` of
/// them, with their byte offset.
pub(crate) fn position_candidates(
    bytes: &[u8],
    skip: &[usize],
    around: usize,
    max: usize,
) -> Vec<(usize, [f64; 3])> {
    let words = words_of(&bytes[..bytes.len().min(MAX_SCAN_BYTES)]);
    let mut out = Vec::new();
    for reg in 0..words.len() / 4 {
        let off = reg * 16;
        if skip.iter().any(|&s| off >= s && off < s + 64) {
            continue;
        }
        let v = [
            f64::from(words[4 * reg]),
            f64::from(words[4 * reg + 1]),
            f64::from(words[4 * reg + 2]),
        ];
        let n = norm(v);
        if v.iter().all(|x| x.is_finite()) && (2.0..1e6).contains(&n) {
            out.push((off, v));
        }
    }
    out.sort_by_key(|(off, _)| off.abs_diff(around));
    out.truncate(max);
    out
}

fn v3(v: [f64; 3]) -> String {
    format!("({:.3},{:.3},{:.3})", v[0], v[1], v[2])
}

/// The log text of a candidate (one line, no title data beyond the numbers).
pub(crate) fn describe(c: &Candidate, delta: Option<&Delta>) -> String {
    let mut text = format!(
        "kind={:?} score={} off=+{} layout={}",
        c.kind,
        c.score,
        c.offset,
        if c.transposed { "columns" } else { "rows" }
    );
    if let Some(v) = c.view_offset {
        text += &format!(" view_off=+{v}");
    }
    if let Some(cam) = &c.camera {
        text += &format!(
            " pos={} fwd={} fov_v={:.2} fov_h={:.2} aspect={:.4} near={:.4} far={} depth={} jitter=({:.5},{:.5}) rel={}",
            v3(cam.pos),
            v3(cam.forward),
            cam.fov_v_deg,
            cam.fov_h_deg,
            cam.aspect,
            cam.near,
            if cam.far.is_infinite() { "inf".to_owned() } else { format!("{:.2}", cam.far) },
            if !cam.planes_ok {
                "unknown"
            } else if cam.reversed {
                "reversed"
            } else {
                "standard"
            },
            cam.jitter[0],
            cam.jitter[1],
            u8::from(cam.relative()),
        );
    }
    if let Some(b) = &c.basis {
        text += &format!(
            " fwd={} right={} up={} fov_v={:.2} fov_h={:.2} aspect={:.4}",
            v3(b.forward),
            v3(b.right),
            v3(b.up),
            b.fov_v_deg,
            b.fov_h_deg,
            b.aspect
        );
    }
    if let (Some(a), Some(b)) = (c.eye_as_view, c.eye_as_world) {
        text += &format!(" eye_if_view={} eye_if_world={}", v3(a), v3(b));
    }
    text += &format!(" inv={} prev={}", u8::from(c.inverse), u8::from(c.prev));
    if let Some(d) = delta {
        text += &format!(
            " since={}f dpos={:.3} dfwd={:.2}deg dfov={:.3}deg",
            d.frames, d.dpos, d.dfwd_deg, d.dfov_deg
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator for junk floats.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 200.0 - 100.0) as f32
        }
    }

    /// `depth = a + b / w` for a near and far plane (`far` of `f64::INFINITY`: infinite).
    fn depth(near: f64, far: f64, reversed: bool) -> (f64, f64) {
        match (reversed, far.is_infinite()) {
            (true, true) => (0.0, near),
            (true, false) => (-near / (far - near), near * far / (far - near)),
            (false, true) => (1.0, -near),
            (false, false) => (far / (far - near), far * near / (near - far)),
        }
    }

    /// `P` in column-vector form: `w = s z`, `depth = a + b / w`; the jitter in NDC.
    fn projection(
        fov_v_deg: f64,
        aspect: f64,
        near: f64,
        far: f64,
        reversed: bool,
        jitter: [f64; 2],
        s: f64,
    ) -> M4 {
        let sy = 1.0 / (fov_v_deg.to_radians() / 2.0).tan();
        let sx = sy / aspect;
        let (a, b) = depth(near, far, reversed);
        [
            [sx, 0.0, jitter[0] * s, 0.0],
            [0.0, sy, jitter[1] * s, 0.0],
            [0.0, 0.0, a * s, b],
            [0.0, 0.0, s, 0.0],
        ]
    }

    /// A view from a position and a yaw and pitch (radians). `right_handed`: the eye looks along -z.
    fn view(pos: [f64; 3], yaw: f64, pitch: f64, right_handed: bool) -> M4 {
        let f = [
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        ];
        let world_up = [0.0, 1.0, 0.0];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let r = cross(world_up, f);
        let r = scale(r, 1.0 / norm(r));
        let u = cross(f, r);
        // (Right-handed: x to the right, z backwards, so the right is the other way round.)
        let r = if right_handed { scale(r, -1.0) } else { r };
        let z = if right_handed { scale(f, -1.0) } else { f };
        let rows = [r, u, z];
        let mut m = IDENTITY;
        for (i, row) in rows.iter().enumerate() {
            m[i][..3].copy_from_slice(row);
            m[i][3] = -dot(*row, pos);
        }
        m
    }

    /// The 16 floats as memory holds them.
    fn words(m: &M4, transposed: bool) -> [f32; 16] {
        let mut w = [0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                w[if transposed { 4 * c + r } else { 4 * r + c }] = m[r][c] as f32;
            }
        }
        w
    }

    /// A buffer of `len` words of junk with the matrices at the given word offsets.
    fn buffer(len: usize, seed: u64, put: &[(usize, [f32; 16])]) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mut w: Vec<f32> = (0..len).map(|_| rng.next()).collect();
        for (at, m) in put {
            w[*at..*at + 16].copy_from_slice(m);
        }
        w.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn a_view_projection_in_junk_is_a_camera_in_every_convention() {
        for transposed in [false, true] {
            for right_handed in [false, true] {
                for (near_p, far_p, reversed) in [
                    (0.1, 5000.0, false),
                    (0.1, 5000.0, true),
                    (0.25, f64::INFINITY, true),
                    (0.05, f64::INFINITY, false),
                ] {
                    let pos = [1203.5, 12.25, -8800.75];
                    let p = projection(
                        60.0,
                        16.0 / 9.0,
                        near_p,
                        far_p,
                        reversed,
                        [0.0, 0.0],
                        if right_handed { -1.0 } else { 1.0 },
                    );
                    let v = view(pos, 0.7, -0.2, right_handed);
                    let w = mul(&p, &v);
                    let bytes = buffer(96, 7, &[(32, words(&w, transposed))]);
                    let found = scan(&bytes, 20);
                    let best = &found[0];
                    let what = format!("{transposed} {right_handed} {near_p} {far_p} {reversed}");
                    assert_eq!(best.kind, Kind::ViewProj, "{what}");
                    assert_eq!(best.offset, 128, "{what}");
                    assert_eq!(best.transposed, transposed, "{what}");
                    let cam = best.camera.as_ref().unwrap();
                    for k in 0..3 {
                        assert!(near(cam.pos[k], pos[k], 0.05), "{what} pos {:?}", cam.pos);
                    }
                    assert!(near(cam.fov_v_deg, 60.0, 0.01), "{what} {}", cam.fov_v_deg);
                    assert!(near(cam.aspect, 16.0 / 9.0, 1e-3), "{what}");
                    assert_eq!(cam.reversed, reversed, "{what}");
                    assert!(
                        near(cam.near, near_p, near_p * 5e-2),
                        "{what} near {}",
                        cam.near
                    );
                    if far_p.is_finite() {
                        assert!(near(cam.far, far_p, far_p * 5e-2), "{what} far {}", cam.far);
                    } else {
                        assert!(
                            cam.far.is_infinite() || cam.far > 1e5,
                            "{what} far {}",
                            cam.far
                        );
                    }
                    // The forward direction is the yaw and pitch's.
                    let want = [
                        0.7f64.sin() * 0.2f64.cos(),
                        -0.2f64.sin(),
                        0.7f64.cos() * 0.2f64.cos(),
                    ];
                    assert!(dot(cam.forward, want) > 0.9999, "{what} {:?}", cam.forward);
                    assert!(best.score >= 60, "{what} score {}", best.score);
                }
            }
        }
    }

    #[test]
    fn the_jitter_comes_out_in_ndc() {
        let p = projection(
            55.0,
            16.0 / 9.0,
            0.1,
            f64::INFINITY,
            true,
            [0.00052, -0.00031],
            -1.0,
        );
        let w = mul(&p, &view([10.0, 2.0, 30.0], 2.0, 0.1, true));
        let found = scan(&buffer(64, 3, &[(16, words(&w, false))]), 1);
        let cam = found[0].camera.as_ref().unwrap();
        assert!(
            near(cam.jitter[0], 0.00052, 1e-6) && near(cam.jitter[1], -0.00031, 1e-6),
            "{:?}",
            cam.jitter
        );
        assert!(near(cam.pos[0], 10.0, 0.01) && near(cam.pos[2], 30.0, 0.01));
    }

    #[test]
    fn a_projection_and_a_view_kept_apart_are_composed() {
        for transposed in [false, true] {
            let p = projection(70.0, 16.0 / 9.0, 0.1, 3000.0, true, [0.0, 0.0], -1.0);
            let v = view([-40.0, 1.7, 220.0], 4.0, 0.3, true);
            let bytes = buffer(
                80,
                11,
                &[(0, words(&p, transposed)), (24, words(&v, transposed))],
            );
            let found = scan(&bytes, 8);
            let composed = found
                .iter()
                .find(|c| c.kind == Kind::Composed && c.score >= 50)
                .expect("composed");
            let cam = composed.camera.as_ref().unwrap();
            assert!(
                near(cam.pos[0], -40.0, 0.01)
                    && near(cam.pos[1], 1.7, 0.01)
                    && near(cam.pos[2], 220.0, 0.01),
                "{:?}",
                cam.pos
            );
            assert!(near(cam.fov_v_deg, 70.0, 0.01));
            assert_eq!(composed.view_offset, Some(96));
        }
    }

    #[test]
    fn the_inverse_and_the_previous_frame_raise_the_score() {
        let p = projection(60.0, 16.0 / 9.0, 0.1, f64::INFINITY, true, [0.0, 0.0], -1.0);
        let w = mul(&p, &view([5.0, 1.0, 5.0], 0.4, 0.0, true));
        let w_old = mul(&p, &view([4.9, 1.0, 4.95], 0.39, 0.0, true));
        let alone = scan(&buffer(96, 5, &[(0, words(&w, false))]), 20);
        let with_inverse = scan(
            &buffer(
                96,
                5,
                &[
                    (0, words(&w, false)),
                    (16, words(&inverse(&w).unwrap(), false)),
                ],
            ),
            20,
        );
        let with_both = scan(
            &buffer(
                96,
                5,
                &[
                    (0, words(&w, false)),
                    (16, words(&inverse(&w).unwrap(), false)),
                    (32, words(&w_old, false)),
                ],
            ),
            20,
        );
        let best = |v: &Vec<Candidate>| {
            v.iter()
                .find(|c| c.offset == 0 && c.kind == Kind::ViewProj)
                .unwrap()
                .clone()
        };
        let (a, b, c) = (best(&alone), best(&with_inverse), best(&with_both));
        assert!(!a.inverse && !a.prev);
        assert!(b.inverse && !b.prev && b.score == a.score + points::INVERSE);
        assert!(c.inverse && c.prev && c.score == b.score + points::PREV);
        assert!(c.camera.as_ref().unwrap().prev_view_proj.is_some());
        // The score of the full set is high.
        assert!(c.score >= 80, "{}", c.score);
    }

    #[test]
    fn another_aspect_is_a_weaker_candidate() {
        let p169 = projection(60.0, 16.0 / 9.0, 0.1, 1000.0, false, [0.0, 0.0], -1.0);
        let p43 = projection(60.0, 4.0 / 3.0, 0.1, 1000.0, false, [0.0, 0.0], -1.0);
        let v = view([0.0, 2.0, 0.0], 1.0, 0.0, true);
        let a = &scan(&buffer(64, 9, &[(8, words(&mul(&p169, &v), false))]), 20)[0];
        let b = &scan(&buffer(64, 9, &[(8, words(&mul(&p43, &v), false))]), 20)[0];
        assert!(
            a.score >= 60 && b.score < 60 && a.score > b.score + 10,
            "{} {}",
            a.score,
            b.score
        );
        assert!(near(b.camera.as_ref().unwrap().aspect, 4.0 / 3.0, 1e-3));
    }

    #[test]
    fn junk_zeros_identity_and_object_transforms_are_not_a_camera() {
        assert!(scan(&buffer(256, 1, &[]), 50).iter().all(|c| c.score < 40));
        assert!(scan(&vec![0u8; 1024], 50).is_empty());
        let id = words(&IDENTITY, false);
        assert!(scan(&buffer(64, 2, &[(0, id), (16, id), (32, id)]), 50)
            .iter()
            .all(|c| c.score < 40));
        // Per-object world matrices: rigid, many, no projection.
        let mut put = Vec::new();
        for i in 0..6 {
            put.push((
                i * 16,
                words(
                    &view([i as f64 * 3.0, 0.5, 9.0], i as f64 * 0.3, 0.0, true),
                    false,
                ),
            ));
        }
        let found = scan(&buffer(96, 4, &put), 100);
        assert!(!found.is_empty());
        assert!(
            found
                .iter()
                .all(|c| c.kind == Kind::ViewOnly && c.score <= points::VIEW_ONLY_CAP),
            "{:?}",
            found.iter().map(|c| (c.kind, c.score)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_shadow_projection_is_not_the_main_camera() {
        // A square, short-range projection with a view (a spotlight's shadow map).
        let p = projection(90.0, 1.0, 0.05, 40.0, true, [0.0, 0.0], -1.0);
        let w = mul(&p, &view([3.0, 8.0, 1.0], 0.0, -1.2, true));
        let found = scan(&buffer(64, 6, &[(0, words(&w, false))]), 20);
        assert!(found[0].score < 60, "{}", found[0].score);
    }

    #[test]
    fn the_view_alone_gives_both_readings_of_the_eye() {
        let v = view([100.0, 2.0, -30.0], 0.5, 0.0, true);
        let found = scan(&buffer(48, 13, &[(0, words(&v, false))]), 5);
        let c = found
            .iter()
            .find(|c| c.kind == Kind::ViewOnly && c.offset == 0)
            .unwrap();
        let eye = c.eye_as_view.unwrap();
        assert!(
            near(eye[0], 100.0, 1e-3) && near(eye[1], 2.0, 1e-3) && near(eye[2], -30.0, 1e-3),
            "{eye:?}"
        );
        let world = c.eye_as_world.unwrap();
        assert!(
            (world[0] - 100.0).abs() > 1.0,
            "the other reading is another place"
        );
    }

    #[test]
    fn a_camera_relative_title_has_a_view_with_no_translation() {
        let p = projection(60.0, 16.0 / 9.0, 0.1, f64::INFINITY, true, [0.0, 0.0], -1.0);
        let w = mul(&p, &view([0.0, 0.0, 0.0], 1.1, 0.2, true));
        let found = scan(
            &buffer(
                64,
                8,
                &[
                    (0, words(&w, false)),
                    (
                        40,
                        [
                            4500.25, 12.5, -900.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0,
                        ],
                    ),
                ],
            ),
            10,
        );
        let c = found.iter().find(|c| c.offset == 0).unwrap();
        // (Its rotation is not the identity, so it reads as a camera at the origin, not a bare projection.)
        assert_eq!(c.kind, Kind::ViewProj);
        assert!(c.camera.as_ref().unwrap().relative());
        let at = position_candidates(
            &buffer(
                64,
                8,
                &[(
                    40,
                    [
                        4500.25, 12.5, -900.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0,
                    ],
                )],
            ),
            &[],
            160,
            64,
        );
        assert!(at
            .iter()
            .any(|(off, v)| *off == 160 && near(v[0], 4500.25, 1e-3)));
    }

    #[test]
    fn the_tracker_reports_the_motion_between_samples() {
        let p = projection(60.0, 16.0 / 9.0, 0.1, 5000.0, true, [0.0, 0.0], -1.0);
        let cam = |pos: [f64; 3], yaw: f64| {
            let w = mul(&p, &view(pos, yaw, 0.0, true));
            decompose(&w).unwrap()
        };
        let mut t = Tracker::default();
        let key = (Kind::ViewProj, 128, 512);
        assert!(t.update(key, 100, &cam([0.0, 2.0, 0.0], 0.0)).is_none());
        let d = t.update(key, 130, &cam([3.0, 2.0, 4.0], 0.5)).unwrap();
        assert_eq!(d.frames, 30);
        assert!(
            near(d.dpos, 5.0, 1e-3)
                && near(d.dfwd_deg, 0.5f64.to_degrees(), 0.01)
                && d.dfov_deg.abs() < 1e-6,
            "{d:?}"
        );
        assert_eq!(temporal_bonus(&d), points::STABLE + points::PLAUSIBLE_STEP);
        // A teleport of 900 m in one frame, or a zoom, earn less.
        let jump = Delta {
            frames: 1,
            dpos: 900.0,
            dfwd_deg: 3.0,
            dfov_deg: 0.0,
            daspect: 0.0,
        };
        assert_eq!(temporal_bonus(&jump), points::STABLE);
        let zoom = Delta {
            frames: 30,
            dpos: 1.0,
            dfwd_deg: 3.0,
            dfov_deg: 4.0,
            daspect: 0.0,
        };
        assert_eq!(temporal_bonus(&zoom), points::PLAUSIBLE_STEP);
    }

    #[test]
    fn the_inverse_of_a_matrix_is_the_matrix_back() {
        let p = projection(60.0, 16.0 / 9.0, 0.1, 5000.0, false, [0.0, 0.0], -1.0);
        let w = mul(&p, &view([9.0, 3.0, 1.0], 0.3, 0.1, true));
        assert!(inverse_pair(&w, &inverse(&w).unwrap()));
        assert!(inverse(&[[0.0; 4]; 4]).is_none());
    }

    /// The three registers the screen-probe passes read: rows of `[A B C]` (or the columns themselves).
    fn ray_registers(
        fwd: [f64; 3],
        right: [f64; 3],
        up: [f64; 3],
        fov_v: f64,
        aspect: f64,
        columns: bool,
    ) -> [f32; 12] {
        let ty = (fov_v.to_radians() / 2.0).tan();
        let tx = ty * aspect;
        let a = scale(right, tx);
        let b = scale(up, ty);
        let c = fwd;
        let mut w = [0f32; 12];
        for k in 0..3 {
            if columns {
                w[k] = a[k] as f32;
                w[4 + k] = b[k] as f32;
                w[8 + k] = c[k] as f32;
            } else {
                w[4 * k] = a[k] as f32;
                w[4 * k + 1] = b[k] as f32;
                w[4 * k + 2] = c[k] as f32;
            }
        }
        w
    }

    #[test]
    fn a_ray_basis_gives_the_turn_and_the_lens_without_a_position() {
        let f = [0.6f64, 0.0, 0.8];
        let r = [0.8f64, 0.0, -0.6];
        let u = [0.0f64, 1.0, 0.0];
        for columns in [false, true] {
            let regs = ray_registers(f, r, u, 60.0, 16.0 / 9.0, columns);
            let mut words = [0f32; 16];
            words[..12].copy_from_slice(&regs);
            let found = scan(&buffer(96, 21, &[(20, words)]), 20);
            let c = found
                .iter()
                .find(|c| c.kind == Kind::RayBasis && c.offset == 80)
                .expect("basis");
            let b = c.basis.as_ref().unwrap();
            assert_eq!(c.transposed, columns);
            assert!(
                dot(b.forward, f) > 0.9999 && dot(b.right, r) > 0.9999 && dot(b.up, u) > 0.9999
            );
            assert!(
                near(b.fov_v_deg, 60.0, 0.01) && near(b.aspect, 16.0 / 9.0, 1e-3),
                "{b:?}"
            );
            assert_eq!(
                c.score,
                points::ASPECT_16_9 + points::FRAME_ONLY + points::BINDS_MANY
            );
            assert!(describe(c, None).contains("kind=RayBasis"));
            assert!(c.tracked_camera().is_some());
        }
        // A rotation is three unit vectors: not a screen.
        let rot = ray_registers(f, r, u, 90.0, 1.0, false);
        let mut words = [0f32; 16];
        words[..12].copy_from_slice(&rot);
        assert!(scan(&buffer(96, 21, &[(20, words)]), 20)
            .iter()
            .all(|c| c.kind != Kind::RayBasis));
    }

    #[test]
    fn junk_never_reads_as_a_camera() {
        for seed in 1..400u64 {
            let found = scan(&buffer(1024, seed * 7919, &[]), 50);
            assert!(found.iter().all(|c| c.score < 40), "seed {seed}");
        }
    }

    #[test]
    fn the_line_reads_the_numbers() {
        let p = projection(60.0, 16.0 / 9.0, 0.1, f64::INFINITY, true, [0.0, 0.0], -1.0);
        let w = mul(&p, &view([1.0, 2.0, 3.0], 0.0, 0.0, true));
        let found = scan(&buffer(64, 1, &[(0, words(&w, false))]), 20);
        let line = describe(&found[0], None);
        assert!(
            line.contains("kind=ViewProj")
                && line.contains("fov_v=60.00")
                && line.contains("far=inf")
                && line.contains("depth=reversed"),
            "{line}"
        );
    }
}

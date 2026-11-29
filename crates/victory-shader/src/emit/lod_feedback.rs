//! Levels of detail the samples ask for, noted for the host (`VICTORY_LOD_FEEDBACK=1`, VRAM4).
//!
//! A texture the title holds from level 0 may never be sampled from it: it fills a few pixels of a distant
//! prop, or it is behind the camera. The host keeps every level the title holds, and the card is short of
//! room. Nothing on the CPU says which levels the shaders reach: most textures are picked by an index a
//! shader computes. So the shader says it, in the frames the host asks for (one in `VICTORY_MINLOD_EVERY`):
//!
//! - after a sample of a 2D, 2D array, cube or 3D texture (not a UAV, not a load, not a buffer), under the
//!   host's user-data dword [`USER_LOD_WINDOW`] (a branch every lane of a wave takes the same way), it takes
//!   the level of detail the sample asked for: `CalculateLevelOfDetail` (unclamped, the bias left out) for the
//!   samples with implicit derivatives of a pixel shader, the level operand of a sample at a level, and 0 for
//!   what has no derivatives to ask (a gather, a sample with gradients, a comparison at level zero, a sample in
//!   a compute shader: its level 0 as the host samples it). 0 is the safe answer: a texture that anything
//!   samples at 0 is never demoted;
//! - in eighths of a level, `min`-ed over the lanes of the wave when the texture is the wave's (a descriptor
//!   loaded by the scalar unit), and written by the first lane with one atomic minimum into the root UAV
//!   `u<SLOT_LOD_FEEDBACK>` at the descriptor's heap slot; a texture each lane picks for itself (a table of
//!   indices in a vector register) is written by the one lane whose number is the slot's hash, with its own
//!   level (a thin sample: the host keeps the least it sees over many waves and frames, and demotes by a margin).
//!
//! The host reads and clears the buffer a few frames after each window (`lodfeed.rs`), turns the heap slot
//! into the placed texture it views and takes the lowest level of any of its views.
//!
//! The root UAV is written by a pixel shader, which moves its depth test after it unless the shader declares
//! `[earlydepthstencil]`: a shader that has no discard of the program's and no depth, coverage or stencil
//! output is given it (`Shader::early_z_unsafe`). One that discards or exports depth keeps the late test and
//! pays for the unordered view in every frame, window or not: the cost the pilot rows measure (V4-3).
//!
//! The switch is read once, when a program is translated, and is part of the shader cache's key.

use super::super::shader::{LOD_FEEDBACK_COUNT, SLOT_LOD_FEEDBACK, USER_LOD_WINDOW};
use super::*;

#[cfg(test)]
thread_local! {
    /// A test's choice of the switch, for its thread only.
    pub(in crate::emit) static TEST_LOD_FEEDBACK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the samples of the shaders note their levels (`VICTORY_LOD_FEEDBACK=1`).
pub(in crate::emit) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOD_FEEDBACK.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOD_FEEDBACK").is_some_and(|v| v == "1"))
}

/// The eighths of a level a level of detail is noted in, and the most it can hold (levels 0 to 15).
pub(in crate::emit) const EIGHTHS: u32 = 8;
/// `waveActiveOp`'s codes.
const MIN: u32 = 2;
const UNSIGNED: u32 = 1;

/// What the sample site gives [`Lower::lod_note`]: its handles and (for a sample with implicit derivatives) the
/// coordinates the level of detail is asked of.
pub(super) struct Sampled {
    /// The texture's and the sampler's handles.
    pub(super) texture: V,
    pub(super) sampler: V,
    /// The coordinates the sample used, past the texture's own dimensions undefined.
    pub(super) coords: [V; 3],
    /// The DXIL sample operation (60 sample, 61 bias, 62 level, 63 gradient, 64 comparison, 65 comparison at 0, 73
    /// gather).
    pub(super) op: u32,
    /// The level a sample at a level asked for.
    pub(super) level: Option<V>,
}

impl<'a> Lower<'a> {
    /// Notes the level of detail of a sample just made, in the block the sample is in; goes on in the block after
    /// the note. Nothing is changed if it returns an error (the descriptor is not one it can index).
    pub(super) fn lod_note(&mut self, src: &Source, s: &Sampled, guard: Option<V>) -> Result<(), Why> {
        use super::super::shader::flags;
        let (index, uniform) = match src {
            Source::Loaded { load, first } => (self.heap_index(*load, *first, false)?, true),
            Source::Fetched { .. } | Source::Lanes { .. } => (self.lane_heap_index(src, false)?, false),
            _ => return Err("a texture chosen by control flow"),
        };
        let implicit = matches!(s.op, 60 | 61 | 64) && self.s.pixel;
        let window = self.host_word(RootType::Other(USER_LOD_WINDOW), 0, 0);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let open = self.s.m.cmp(c, pred::NE, window, zero);
        let outer = self.begin_guarded(Some(open));
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let lod = match s.level {
            Some(level) => level,
            None if implicit => {
                let unclamped = self.s.m.bool(false);
                let [x, y, z] = s.coords;
                self.s.op(c, "calculateLOD.f32", Attr::ReadOnly, f32t, 81, &[s.texture, s.sampler, x, y, z, unclamped])
            }
            None => self.s.m.f32(0),
        };
        // Eighths of a level, from 0 to 15 levels (the host's views start at level 0 of what it keeps; a
        // negative level, a NaN and nothing sampled at all are level 0: the lower bound is the safe one).
        let (lowest, highest) = (self.s.m.f32(0), self.s.m.f32(15.0f32.to_bits()));
        let lod = self.binary(35, lod, lowest);
        let lod = self.binary(36, lod, highest);
        let eighths = self.s.m.f32((EIGHTHS as f32).to_bits());
        let scaled = self.s.m.bin(c, Bin::Mul, lod, eighths);
        let value = self.s.m.cast(c, Cast::FpToUi, scaled, i32t);
        self.s.flags |= flags::WAVE_OPS;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let (value, chosen) = if uniform {
            // The least of the wave's lanes that run (a lane the program has off took coordinates from nowhere),
            // written by the first of them.
            let none = self.s.m.i32(u32::MAX);
            let value = match guard {
                Some(g) => self.s.m.select(c, g, value, none),
                None => value,
            };
            let (op, unsigned) = (self.s.m.i8(MIN as u8), self.s.m.i8(UNSIGNED as u8));
            let least = self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[value, op, unsigned]);
            let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[lane]);
            let mine = self.s.m.cmp(c, pred::EQ, lane, first);
            // (Nothing but "not sampled" came of the wave: nothing to write.)
            let some = self.s.m.cmp(c, pred::NE, least, none);
            (least, self.s.m.bin(c, Bin::And, mine, some))
        } else {
            // The one lane whose number is the hash of the slot it picked: a thin sample of the wave.
            let k5 = self.s.m.i32(5);
            let k31 = self.s.m.i32(31);
            let high = self.s.m.bin(c, Bin::LShr, index, k5);
            let mixed = self.s.m.bin(c, Bin::Xor, index, high);
            let hash = self.s.m.bin(c, Bin::And, mixed, k31);
            let mine = self.s.m.cmp(c, pred::EQ, lane, hash);
            let mine = match guard {
                Some(g) => self.s.m.bin(c, Bin::And, mine, g),
                None => mine,
            };
            (value, mine)
        };
        let inner = self.begin_guarded(Some(chosen));
        let c = self.cur;
        let notes = self.s.root_uav_handle(SLOT_LOD_FEEDBACK);
        let last = self.s.m.i32(LOD_FEEDBACK_COUNT - 1);
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let k2 = self.s.m.i32(2);
        let at = self.s.m.bin(c, Bin::Shl, slot, k2);
        let (iu, unsigned_min) = (self.s.m.undef(i32t), self.s.m.i32(6));
        self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[notes, unsigned_min, at, iu, iu, value]);
        self.end_guarded(inner, &[]);
        self.end_guarded(outer, &[]);
        self.s.lod_notes = true;
        Ok(())
    }
}

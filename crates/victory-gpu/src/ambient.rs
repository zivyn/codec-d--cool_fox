//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset: `0.8`, the built-in default (`defaults.rs`); `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `<share>,floor:<level>`: the estimate, and nowhere less than the
//!   constant `<level>` (the estimate follows the light of the visible
//!   surfaces, so a room only a sun patch lights has a mean near nothing and
//!   the stand-in leaves it dark; the floor holds it up).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! The title has several programs that resolve the diffuse light (the
//! variants of `CS_ScreenProbes_TemporalResolve`); they keep the image and
//! the depth at other places in their tables, but at the same shader
//! registers, so the places are taken from each program's own resource
//! list ([`places`]). A program the stand-in cannot follow says why, once,
//! and every few hundred frames a line counts what each did ([`report`]).
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//!
//! `VICTORY_AMBIENT_GAIN=<multiple>` (1.6; `=1` is the light of before integ/validation-32) scales the light the stand-in puts in (`<share>`, `floor:` and
//! `constant:` alike) and can be flipped while the title runs (`VICTORY_AB`, diagnostics builds): the A/B for
//! "is the picture short of indirect light" without a process pair for each value. It changes nothing else
//! (not the air, not what the title's own program left); the estimate follows it by the feedback of the frame
//! before, so the picture moves by more than the multiple in a room the stand-in lights alone.
//!
//! `VICTORY_AMBIENT_TRUST=<multiple>` (4) bounds what the program left by that multiple of
//! the estimate; 0 drops it: the light is the estimate alone (no colour from stale memory). Live in the A/B
//! (diagnostics builds), like the gain.
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around, and with `,max:<level>`
//! by a constant too (the multiple alone grows with the room). The multiple is live in the A/B
//! (`VICTORY_AB=12,VICTORY_AMBIENT_AIR=0`: A the built-in 1.5, B the title's own air, no bound):
//! the console's picture has a warm veil that grows toward the window, and this tells how much of
//! the walls' light and of that gradient is the air the bound holds down (GI3).
//!
//! `VICTORY_AMBIENT_AIR_CLIP=<luma>` (20, today's) is how much one cell of the light visible surfaces send out may count for in
//! the room mean the air's bound is a multiple of. The cells are clipped at luma 20 each (`keep`), so a few bright ones (a sunlit
//! gate or window, 5 % of the picture) carry the whole mean of a dark room (0.95 x 0.05 + 0.05 x 20 = 1.0, twenty times the
//! room's own light) and the bound of 1.5 x the mean then bounds nothing: the air is the title's own, an orange veil. A value of
//! 1 to 3 gives such cells a share of their size (DAYROOM3: the fog that comes and goes in the dayroom follows what the camera
//! sees through the gate). Only the air's reference changes (a second slow mean kept next to the first); the estimate of the
//! surfaces' light is untouched. Live in the A/B like the multiple.
//!
//! `VICTORY_AMBIENT_AIR_ROBUST=<k>` (0, off) and `VICTORY_AMBIENT_AIR_REACH=<K>` (0, off) are the other two ways to the same end
//! (DAYROOM4). The fixed clip above does not know the room: 2 is a few times what a dim room sends out (about 0.04 on a wall) and
//! five hundred times too small a cap for a lit one. `_ROBUST` clips each cell at `k` times the MEDIAN cell (a log histogram of the
//! 2,304 cells, one dispatch), so a gate that fills 5 % of the picture is a few times the room and no more, however bright it is,
//! and a bright room (a median of its own) keeps its light. The air's bound also follows the light of the surface a ray ends on
//! (`lerp(reference, surface, depth fraction)`: that is how the air toward a window may be as bright as the sky), and a sunlit
//! floor or gate that the title lights up lends the air in front of it all of that light; `_REACH` caps that surface term at
//! `K` times the reference, so the air toward the lit gate is at most `K x` what the room's own light makes it. Both read the
//! second slow mean, both are live in the A/B, and with neither set the picture is what it was.
//!
//! `VICTORY_AMBIENT_DIRECTION=<k>` (1.2) is the weight of the directional term of the estimate (the
//! first-order harmonics: a surface faces the brighter side of what is seen). 0 leaves the mean alone,
//! which is the way to tell, in one process (`VICTORY_AB`), how much of a wall's light the direction
//! gives (the wall faces the camera, so the term is small there by construction: GI3).
//!
//! `VICTORY_SUN_BOUNCE=<strength>` (0, off; live in the A/B) adds a warm lobe to the estimate of the surfaces that face a large lit
//! area (BOUNCE2): the console's cell wall is lit by the sun's patch and the bright window (salmon, +20 % in coded values
//! next to the window), the estimate is the mean of everything seen. A cell of the light the surfaces send out counts as lit when
//! it is above the slow mean (the sunlit lawn, sky, walls and floor: sun times albedo, so the albedo of lit surfaces is in it); each
//! point keeps the mean radiance of its lit cells, the share of its surroundings they cover (weighted as the estimate's own
//! cells are) and the mean direction to them. A surface takes `strength x share x lobe x radiance`, in the colour of the lit
//! cells, with `lobe = 0.5 + 0.5 cos` (the angle of its normal to that direction: a wall in the plane of the window still gets
//! half of it, which is the light that comes from the room's own sunlit patch, off screen). Bounded so a dark room does not
//! glow: it is zero while the lit cells cover less than 8 % of the surroundings (a lit gate or a lamp in a dark hall), it is
//! at most 0.75 of the estimate itself (so the loop of the estimate and the radiance it feeds, which the cells clip at luma 20,
//! grows by at most 1.75 a round) and it rides on the estimate, so the share of `VICTORY_AMBIENT` and the gain apply to it. Where the title keeps its sun's direction and
//! colour is not known (no capture holds the lighting constants), so the lobe's axis is the mean direction to the lit cells.
//!
//! `VICTORY_AMBIENT_TINT=<k>` (0, off; live in the A/B; LIGHT1) turns the colour of the estimate toward the colour of the light the
//! lit surfaces send out, and only the colour: the estimate's luma is kept, so it brightens nothing and a dark room stays dark.
//! The light a sunlit surface sends out is the sun's colour times that surface's albedo, which is the colour of one bounce, and the
//! estimate (the mean of everything seen, the dark and the glare included) is greyer than that. The same lit cells and the same
//! gate as the lobe above (zero while they cover under 8 % of the surroundings: night, a lamp in a hall), so a room with no sun
//! patch is untouched. `k` is the share of the way (1: the lit cells' colour; up to 2 goes beyond it, each channel kept within a
//! factor of 3 of the estimate's own before the luma is put back). `VICTORY_AMBIENT_WARM=<w>` (unset: the lit cells' own colour)
//! names the colour instead, for tuning by eye while the title's sun colour is not located: `w` from 0 (neutral) to 1 (red : green :
//! blue = 1 : 0.54 : 0.14, the colour of the light the console's store has and ours lacks, measured on the video's frame against the
//! pilot's).
//!
//! With the structure builder on (`VICTORY_BVH_BUILDER=1`) the stand-in runs as a floor under the title's own traced light
//! (`VICTORY_AMBIENT_RT=0` lets it rest once the builder has run, as it did before RTB4): what the program left is
//! kept up to 64 times the estimate (`VICTORY_AMBIENT_TRUST` is not read), so a bounce that the rays
//! really found stays, and where the rays still find nothing (the structures are not complete) the
//! estimate holds the surface up. With `=0` the stand-in rests once the builder has run.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else {
        None
    }
}

/// Root parameter and place in its table, in dwords.
pub(crate) type Place = (u8, u32);

/// Where a program has the images the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Places {
    /// The image the program writes (the diffuse light, R9G9B9E5 as 32-bit
    /// integers; the light visible surfaces send out; the air's light).
    pub(crate) image: Place,
    /// The scene's depth (the resolve reads it; else the image again).
    pub(crate) depth: Place,
}

/// Shader registers (in every variant of a program, at whatever place its
/// table gives them): of the image written and, for the resolve, of the depth.
const LIGHT_REGISTER: u32 = 36;
const DEPTH_REGISTER: u32 = 213;
const RADIANCE_REGISTER: u32 = 45;
const AIR_REGISTER: u32 = 44;

/// Where the program with these used resources has what the stand-in needs,
/// or why it has not.
pub(crate) fn places(role: Role, used: &[victory_shader::UsedResource]) -> Result<Places, &'static str> {
    use victory_shader::{ResourceType, RootType};
    let find = |kind, register, none, twice| -> Result<Place, &'static str> {
        let mut found = used.iter().filter(|u| u.kind == kind && u.lower_bound == register);
        let first = found.next().ok_or(none)?;
        if found.next().is_some() {
            return Err(twice);
        }
        if first.root != RootType::Table {
            return Err("its image is not in a descriptor table");
        }
        Ok((first.slot, first.table_offset_dwords))
    };
    let register = match role {
        Role::Resolve => LIGHT_REGISTER,
        Role::Radiance => RADIANCE_REGISTER,
        Role::Air => AIR_REGISTER,
    };
    let image = find(ResourceType::Uav, register, "no image at the register it writes", "two images at the register it writes")?;
    let depth = match role {
        Role::Resolve => find(ResourceType::Srv, DEPTH_REGISTER, "no depth at the register it reads", "two depths at the register it reads")?,
        Role::Radiance | Role::Air => image,
    };
    Ok(Places { image, depth })
}

/// The name of the program, as the container has it: from the part of the
/// name that gave it its role to the end of the word.
pub(crate) fn variant_name(container: &[u8]) -> String {
    const STARTS: [&[u8]; 3] = [b"CS_ScreenProbes_TemporalResolve", b"CS_CacheScreenSpaceRadiance", b"CS_AccumulateLocalLightInscatteringVolume"];
    for start in STARTS {
        if let Some(at) = container.windows(start.len()).position(|w| w == start) {
            let word = container[at..].iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'_').count();
            return String::from_utf8_lossy(&container[at..at + word]).into_owned();
        }
    }
    String::new()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    /// The share of the estimate, and the constant it does not go below.
    Estimate(f32, f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let mut parts = set.split(',');
    let head = parts.next().unwrap_or_default().trim();
    match head.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(head).map_or(Set::Off, |share| {
            let floor = parts.find_map(|p| p.trim().strip_prefix("floor:").and_then(number));
            Set::Estimate(share, floor.unwrap_or(0.0))
        }),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&crate::defaults::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// Whether the stand-in is asked for (it still rests where the title's rays
/// find something: [`BUILDER_RUNS`]).
pub(crate) fn wanted() -> bool {
    set() != Set::Off
}

/// Why the stand-in does nothing while the structure builder runs.
pub(crate) const BUILDER_RUNS: &str = "the structure builder runs (the title's rays find something)";

/// What `VICTORY_AMBIENT_AIR=<multiple>[,max:<level>]` asks for: the most the air scatters,
/// as a multiple of the light around, and nowhere more than the constant `<level>` (the
/// multiple alone grows with the room: a bright room's air may then scatter a lot; the level
/// is in the light image's unit, as `floor:` is). Unset or 0: what the title has.
fn air_setting(set: &str) -> (f32, f32) {
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let mut parts = set.split(',');
    let multiple = parts.next().and_then(number).unwrap_or(0.0);
    let most = parts.find_map(|p| p.trim().strip_prefix("max:").and_then(number)).unwrap_or(f32::MAX);
    (multiple, most)
}

fn air_set() -> (f32, f32) {
    static SET: OnceLock<(f32, f32)> = OnceLock::new();
    *SET.get_or_init(|| air_setting(&crate::defaults::var("VICTORY_AMBIENT_AIR").unwrap_or_default()))
}

/// The multiple of `VICTORY_AMBIENT_AIR` for the text of a phase (`None`: the variable unset, the built-in one).
fn parse_air(text: Option<&str>) -> f32 {
    air_setting(text.or_else(|| crate::defaults::default_of("VICTORY_AMBIENT_AIR")).unwrap_or_default()).0
}

/// The multiple now (live in the A/B: read at each dispatch of the air's program; 0 leaves the title's air alone).
fn air() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_AIR", f32, parse_air)
}

/// `VICTORY_AMBIENT_DIRECTION`: the weight of the directional term, 0 up to 8; anything else is the built-in 1.2.
const DIRECTION: f32 = 1.2;

fn parse_direction(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.0..=8.0).contains(v)).unwrap_or(DIRECTION)
}

/// The weight now (live in the A/B, read at each dispatch of the resolve).
fn direction() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_DIRECTION", f32, parse_direction)
}

/// `VICTORY_SUN_BOUNCE`: the strength of the warm lobe, 0 (off) up to 4; unset or anything else is off.
const SUN_BOUNCE: f32 = 0.0;

fn parse_sun_bounce(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.0..=4.0).contains(v)).unwrap_or(SUN_BOUNCE)
}

/// The strength now (live in the A/B, read at each dispatch of the resolve).
fn sun_bounce() -> f32 {
    crate::ab::live_value!("VICTORY_SUN_BOUNCE", f32, parse_sun_bounce)
}

/// A point's lit cells count only from this share of its surroundings, in full from the second (smoothstep); the lobe
/// is at most this much of the estimate; a cell is lit from the slow mean up, in full at this much above it.
/// (The pass has them as `#define`s; these are the CPU model's, and a test holds the two together.)
#[cfg(test)]
const SUN_SHARE_FROM: f32 = 0.08;
#[cfg(test)]
const SUN_SHARE_TO: f32 = 0.25;
#[cfg(test)]
const SUN_CAP: f32 = 0.75;
#[cfg(test)]
const SUN_LIT_SPAN: f32 = 1.5;

/// Says the strength of the lobe when it begins and each time it changes (the A/B flips it).
fn note_sun_bounce(strength: f32) {
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LAST.swap(strength.to_bits(), std::sync::atomic::Ordering::Relaxed) != strength.to_bits() {
        tracing::info!(strength, "ambient stand-in: the warm lobe of the surfaces that face a lit area has this strength (VICTORY_SUN_BOUNCE)");
    }
}

/// `VICTORY_AMBIENT_TINT`: how far the estimate's colour is turned toward the lit cells' (or `VICTORY_AMBIENT_WARM`'s), 0 (off) up
/// to 2; unset or anything else is off.
const TINT: f32 = 0.0;

fn parse_tint(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.0..=2.0).contains(v)).unwrap_or(TINT)
}

/// The tint now (live in the A/B, read at each dispatch of the resolve).
fn tint() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_TINT", f32, parse_tint)
}

/// `VICTORY_AMBIENT_WARM`: the warmth of the colour the tint aims at, 0 (neutral) to 1; unset or anything else is -1, the colour of
/// the lit cells.
const WARM_OFF: f32 = -1.0;

fn parse_warm(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.0..=1.0).contains(v)).unwrap_or(WARM_OFF)
}

/// The warmth now (live in the A/B).
fn warm() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_WARM", f32, parse_warm)
}

/// The colour a full `VICTORY_AMBIENT_WARM=1` aims at, as the part of the red a channel keeps: green `1 - 0.46`, blue `1 - 0.86`.
/// (The pass has them written out; a test holds the two together.)
#[cfg(test)]
const WARM_GREEN: f32 = 0.46;
#[cfg(test)]
const WARM_BLUE: f32 = 0.86;
/// How far one channel may move from the estimate's own while its colour is turned (the pass has it as a `#define`).
#[cfg(test)]
const TINT_SPAN: f32 = 3.0;

/// Says the tint when it begins and each time it changes (the A/B flips it).
fn note_tint(tint: f32, warm: f32) {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = (u64::from(tint.to_bits()) << 32) | u64::from(warm.to_bits());
    if LAST.swap(now, std::sync::atomic::Ordering::Relaxed) != now {
        tracing::info!(tint, warm, "ambient stand-in: the estimate's colour is turned toward the lit cells' (warm -1) or the warm colour (VICTORY_AMBIENT_TINT, VICTORY_AMBIENT_WARM)");
    }
}

/// `VICTORY_AMBIENT_AIR_CLIP`: what one cell may count for in the air's reference mean, in the light image's unit; 0.05 up to 1000,
/// anything else (or unset) is the cells' own clip, 20 (no change).
const AIR_CLIP: f32 = 20.0;

fn parse_air_clip(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.05..=1000.0).contains(v)).unwrap_or(AIR_CLIP)
}

/// The clip now (live in the A/B, read at each dispatch of the programs that use it).
fn air_clip() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_AIR_CLIP", f32, parse_air_clip)
}

/// `VICTORY_AMBIENT_AIR_ROBUST=<k>` (DAYROOM4): the air's reference mean counts no cell for more than `k` times the median cell's
/// luma (and never more than `VICTORY_AMBIENT_AIR_CLIP`), so a lit gate or a lamp in a dark room is a few times what the room is
/// and not twenty (or five hundred) times. 0.5 up to 64; unset, 0 or anything else is off (the fixed clip alone).
const AIR_ROBUST: f32 = 0.0;

fn parse_air_robust(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.5..=64.0).contains(v)).unwrap_or(AIR_ROBUST)
}

/// The multiple now (live in the A/B, read at each dispatch of the programs that use it).
fn air_robust() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_AIR_ROBUST", f32, parse_air_robust)
}

/// `VICTORY_AMBIENT_AIR_REACH=<K>` (DAYROOM4): the surface a ray of the air ends on lends the air's bound at most `K` times the
/// room's reference (the second slow mean, so it is as robust as `VICTORY_AMBIENT_AIR_ROBUST` and the clip make it). 0.5 up to
/// 64; unset, 0 or anything else is off (the bound follows the light of the surface seen, whatever it is).
const AIR_REACH: f32 = 0.0;

fn parse_air_reach(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok()).filter(|v: &f32| v.is_finite() && (0.5..=64.0).contains(v)).unwrap_or(AIR_REACH)
}

/// The multiple now (live in the A/B, read at each dispatch of the air's program).
fn air_reach() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_AIR_REACH", f32, parse_air_reach)
}

/// Whether the stand-in also runs while the structure builder lights, as a floor under the title's own traced light.
/// With the builder (`VICTORY_BVH_BUILDER=1`) it does unless `VICTORY_AMBIENT_RT=0`; without the builder the question does
/// not arise and the answer is no (the title's light is then the stand-in's own and `VICTORY_AMBIENT_TRUST` rules it).
/// Live in the A/B (`VICTORY_AB=12,VICTORY_AMBIENT_RT=0`: A the floor, B the stand-in at rest once the builder has run;
/// read at each dispatch, nothing is kept between them).
pub(crate) fn with_traced() -> bool {
    crate::ab::live_value!("VICTORY_AMBIENT_RT", bool, parse_traced)
}

fn parse_traced(text: Option<&str>) -> bool {
    static BUILDER: OnceLock<bool> = OnceLock::new();
    let builder =
        *BUILDER.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"));
    traced_floor(builder, text)
}

/// [`with_traced`] from its parts: the builder is asked for, and the text of `VICTORY_AMBIENT_RT` (`None`: unset).
/// RTB4: with the builder on and the stand-in at rest, the title's own traced light was all a cell wall got (28 % of the
/// linear light it has with the stand-in, which is the stand-in's 68 % share that gi3b measured), whatever the structures
/// held, so the floor is the default there.
fn traced_floor(builder: bool, text: Option<&str>) -> bool {
    builder && text.map(str::trim) != Some("0")
}

/// How far what the title's program left may be believed when it has traced it (`VICTORY_AMBIENT_RT`).
const TRACED_TRUST: f32 = 64.0;

/// How far what the title's program left may be believed, as a multiple of the estimate
/// (`VICTORY_AMBIENT_TRUST=<multiple>`; unset: 4). What it left is bounded in brightness by
/// this much of the estimate, but keeps its own colour, and in the blocks of memory nothing
/// wrote that colour is whatever the memory held (it changes from one run to the next).
/// 0: none of it, the light is the estimate alone. Live in the A/B (`VICTORY_AB=12,VICTORY_AMBIENT_TRUST=0`: A the
/// built-in 4, B the estimate alone; read at each dispatch of the resolve): in one process, the picture with and
/// without what the title's own program left (SIL1: whether the dark silhouette on the cell's left wall is in that
/// light or in a term that comes after it).
fn trust() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_TRUST", f32, parse_trust_text)
}

fn parse_trust_text(text: Option<&str>) -> f32 {
    parse_trust(text.unwrap_or_default())
}

fn parse_trust(set: &str) -> f32 {
    set.trim().parse().ok().filter(|v: &f32| v.is_finite() && (0.0..=64.0).contains(v)).unwrap_or(4.0)
}

/// The gain with the variable unset (integ/validation-32: measured by EXPO-A1, EXPO3-C1 and EXPO3-N1: 1.6 closes about
/// half of the gap of the walls and posters to the console, +3 to 5 % in the dayroom, no overshoot, no white).
const DEFAULT_GAIN: f32 = 1.6;

/// `VICTORY_AMBIENT_GAIN`: a multiple above 0 and up to 16; unset, or anything else, is [`DEFAULT_GAIN`] (`=1`: no change
/// to the light the stand-in estimates).
fn parse_gain(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &f32| v.is_finite() && *v > 0.0 && *v <= 16.0)
        .unwrap_or(DEFAULT_GAIN)
}

/// The gain now (live in the A/B: read at each dispatch, so the two arms differ from the next frame on).
fn gain() -> f32 {
    crate::ab::live_value!("VICTORY_AMBIENT_GAIN", f32, parse_gain)
}

/// Says the gain the stand-in works with, when it begins and each time it changes (the A/B flips it): a run's log then
/// shows that `VICTORY_AMBIENT_GAIN` took effect, in either mode, whatever the pictures say (EXPO4).
fn note_gain(times: f32) {
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LAST.swap(times.to_bits(), std::sync::atomic::Ordering::Relaxed) != times.to_bits() {
        tracing::info!(gain = times, "ambient stand-in: the light it puts in is multiplied by the gain (VICTORY_AMBIENT_GAIN)");
    }
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=20, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
// Float4s a point keeps: red, green, blue (each a direction and a mean), the lit cells' light and share, their direction.
#define STRIDE 5
#define SUN_SHARE_FROM 0.08
#define SUN_SHARE_TO 0.25
#define SUN_CAP 0.75
#define SUN_LIT_SPAN 1.5
// (VICTORY_AMBIENT_TINT) how far a channel may move from the estimate's own, and the warm colour's green and blue (lost from the red).
#define TINT_SPAN 3.0
#define WARM_GREEN 0.46
#define WARM_BLUE 0.86
// The median of the cells by a histogram of their luma: BINS_PER_OCTAVE bins an octave from 2^-ROBUST_LOW up; the floor is
// the least the air's robust clip is.
#define BINS 64
#define BINS_PER_OCTAVE 3.5
#define ROBUST_LOW 13.0
#define ROBUST_FLOOR 0.02
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float base; float air_max; float direction;
    float air_clip; float sun;
    float air_robust; float air_reach;
    float tint; float warm;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are.
RWStructuredBuffer<float4> cells : register(u1);
// STRIDE a point: red, green and blue, each a mean and a direction; then what the lobe needs.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        sum += c / max(1.0, dot(c, LUMA) / 20.0);
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0, sum2 = 0;
    // The most one cell counts for in the air's reference: the fixed clip, or (VICTORY_AMBIENT_AIR_ROBUST) a multiple of
    // the median cell, so a gate or a lamp in a dark room counts for a few times what the room is and no more.
    float clip = air_clip;
    if (air_robust > 0.0) {
        uint hist[BINS];
        for (uint b = 0; b < BINS; b++) hist[b] = 0;
        [loop] for (uint j = 0; j < CELLS; j++) {
            float l = max(dot(cells[j].rgb, LUMA), exp2(-ROBUST_LOW));
            hist[clamp(int((log2(l) + ROBUST_LOW) * BINS_PER_OCTAVE), 0, BINS - 1)]++;
        }
        uint below = 0, at_median = 0;
        [loop] for (uint m = 0; m < BINS; m++) {
            below += hist[m];
            if (below * 2 >= CELLS) { at_median = m; break; }
        }
        float median = exp2((float(at_median) + 0.5) / BINS_PER_OCTAVE - ROBUST_LOW);
        clip = min(clip, max(air_robust * median, ROBUST_FLOOR));
    }
    for (uint i = 0; i < CELLS; i++) {
        float3 c = cells[i].rgb;
        sum += c;
        // The air's reference: the same cells, none counting for more than the clip.
        sum2 += c / max(1.0, dot(c, LUMA) / clip);
    }
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
    float4 was2 = cells[2 * CELLS + 1];
    float3 now2 = sum2 / CELLS;
    cells[2 * CELLS + 1] = float4(was2.a > 0.0 ? lerp(was2.rgb, now2, follow) : now2, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    // The lit cells: above the slow mean, in full at SUN_LIT_SPAN means above it.
    float lit_w = 0;
    float3 lit_c = 0, lit_d = 0;
    float tl = max(dot(cells[CELLS].rgb, LUMA), 1e-6);
    // (Only with VICTORY_SUN_BOUNCE or VICTORY_AMBIENT_TINT: a uniform test, so that the loop is what it was without them.)
    bool bounce = sun > 0.0 || tint > 0.0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
        if (bounce) {
            float s = saturate((dot(L, LUMA) - tl) / (SUN_LIT_SPAN * tl));
            lit_w += w * s;
            lit_c += w * s * L;
            lit_d += w * s * dir;
        }
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * STRIDE;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
    float inv = lit_w > 1e-9 ? 1.0 / lit_w : 0.0;
    points[at0 + 3] = float4(lit_c * inv, lit_w / whole);
    points[at0 + 4] = float4(lit_d * inv, 0.0);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * STRIDE;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float room = dot(cells[2 * CELLS + 1].rgb, LUMA);
    float there = dot(seen_there, LUMA);
    // (VICTORY_AMBIENT_AIR_REACH) the surface the ray ends on may not lend the air more than this many times the room's
    // reference: the sunlit floor or gate behind it is not what lights the air in between.
    if (air_reach > 0.0) there = min(there, air_reach * room);
    float cap = min(air * lerp(room, there, far), air_max);
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0, sl = 0;
    float3 sd = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * STRIDE;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        if (sun > 0.0 || tint > 0.0) {
            sl += w * points[at0 + 3];
            sd += w * points[at0 + 4].xyz;
        }
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + direction * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    if (sun > 0.0) {
        // The warm lobe: the lit cells' light, in their colour, for a surface that faces them; none from a small lit
        // area (a gate, a lamp), and never more than SUN_CAP of the estimate.
        float3 lc = sl.rgb / sum;
        float share = smoothstep(SUN_SHARE_FROM, SUN_SHARE_TO, sl.a / sum);
        float3 ld = sd / sum;
        float dl = length(ld);
        float facing = dl > 0.05 ? dot(n, ld / dl) : 0.0;
        float lobe = saturate(0.5 + 0.5 * facing);
        float ll = dot(lc, LUMA);
        float want = sun * share * lobe * (sl.a / sum) * ll;
        float most_b = SUN_CAP * dot(all, LUMA);
        float b = min(want, most_b);
        found += lc / max(ll, 1e-6) * b;
    }
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    if (tint > 0.0) {
        // The colour of one bounce: what the lit cells send out is the sun's colour times the albedo of what it lights. Only the
        // colour moves (the luma is put back), and only where the lit cells cover enough of the surroundings, as the lobe's gate.
        float gate = smoothstep(SUN_SHARE_FROM, SUN_SHARE_TO, sl.a / sum);
        float3 sunlit = sl.rgb / sum;
        float3 target = warm >= 0.0 ? float3(1.0, 1.0 - WARM_GREEN * warm, 1.0 - WARM_BLUE * warm) : sunlit;
        target /= max(dot(target, LUMA), 1e-6);
        float was_luma = dot(found, LUMA);
        float3 have = found / max(was_luma, 1e-6);
        float3 turned = clamp(have + tint * gate * (target - have), have / TINT_SPAN, have * TINT_SPAN);
        found = turned / max(dot(turned, LUMA), 1e-6) * was_luma;
    }
    found = max(found, float3(1.0, 0.98, 0.94) * base * open);
    float3 was = unpack(light[p]);
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    light[p] = pack(max(was, found));
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 2) * 16;
const POINT_BYTES: u64 = 160 * 90 * 80;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    crate::host::ours::drain(crate::host::ours::Site::Ambient);
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; the
/// size of the image it raised, or why it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> Result<[u32; 2], &'static str> {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return Err("the passes did not build");
    };
    let (level, constant, base) = match set() {
        Set::Off => return Err("not asked for"),
        Set::Estimate(level, floor) => (level, 0.0f32, floor),
        Set::Constant(level) => (0.0, level, 0.0),
    };
    let times = gain();
    note_gain(times);
    let (level, constant, base) = (level * times, constant * times, base * times);
    if role != Role::Radiance && constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return Err("the light of the frame before is not kept yet (no program that keeps it ran)");
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return Err("the air is not bounded (VICTORY_AMBIENT_AIR unset, or a constant)");
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 20];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = (if with_traced() { TRACED_TRUST } else { trust() }).to_bits();
    words[10] = air().to_bits();
    words[11] = base.to_bits();
    words[12] = air_set().1.to_bits();
    words[13] = direction().to_bits();
    words[14] = air_clip().to_bits();
    let sun = sun_bounce();
    note_sun_bounce(sun);
    words[15] = sun.to_bits();
    words[16] = air_robust().to_bits();
    words[17] = air_reach().to_bits();
    let (tint, warm) = (tint(), warm());
    note_tint(tint, warm);
    words[18] = tint.to_bits();
    words[19] = warm.to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    Ok(views.size)
}

/// What the stand-in did, per program (variant) of the title.
#[derive(Default)]
struct Coverage {
    variants: Vec<Variant>,
    /// The frame of the last report.
    since: u64,
}

const APPLIED: &str = "applied";

struct Variant {
    hash: String,
    name: String,
    role: Role,
    /// Since the last report: dispatches raised, and the ones not, by why.
    applied: u64,
    skipped: Vec<(&'static str, u64)>,
    /// Over the run.
    applied_total: u64,
    skipped_total: u64,
    /// The outcomes already told (once each, over the run).
    told: Vec<&'static str>,
}

impl Coverage {
    /// Counts one dispatch; whether its outcome is new for the program (and
    /// so is told).
    fn note(&mut self, hash: &str, name: impl FnOnce() -> String, role: Role, outcome: Result<(), &'static str>) -> bool {
        let at = match self.variants.iter().position(|v| v.hash == hash) {
            Some(at) => at,
            None => {
                self.variants.push(Variant {
                    hash: hash.to_owned(),
                    name: name(),
                    role,
                    applied: 0,
                    skipped: Vec::new(),
                    applied_total: 0,
                    skipped_total: 0,
                    told: Vec::new(),
                });
                self.variants.len() - 1
            }
        };
        let v = &mut self.variants[at];
        let key = match outcome {
            Ok(()) => {
                v.applied += 1;
                v.applied_total += 1;
                APPLIED
            }
            Err(why) => {
                v.skipped_total += 1;
                match v.skipped.iter_mut().find(|s| s.0 == why) {
                    Some(s) => s.1 += 1,
                    None => v.skipped.push((why, 1)),
                }
                why
            }
        };
        let new = !v.told.contains(&key);
        if new {
            v.told.push(key);
        }
        new
    }

    /// The report lines for the frames since the last report (the first is
    /// the sum), and the counts start again.
    fn report(&mut self, frame: u64) -> Vec<String> {
        use std::fmt::Write;
        let frames = frame - self.since;
        self.since = frame;
        let mut lines = Vec::new();
        let (mut applied, mut skipped) = (0, 0);
        for v in &mut self.variants {
            let n: u64 = v.skipped.iter().map(|s| s.1).sum();
            applied += v.applied;
            skipped += n;
            let mut why = String::new();
            for (reason, count) in v.skipped.iter().filter(|s| s.1 > 0) {
                let _ = write!(why, " skipped {count}: {reason};");
            }
            lines.push(format!(
                "{:?} {} ({}): applied {} of {} dispatches in {frames} frames, {} of {} so far;{why}",
                v.role,
                v.name,
                v.hash,
                v.applied,
                v.applied + n,
                v.applied_total,
                v.applied_total + v.skipped_total,
            ));
            v.applied = 0;
            v.skipped.clear();
        }
        lines.insert(0, format!("{} programs seen; {applied} dispatches raised, {skipped} not, in {frames} frames", self.variants.len()));
        lines
    }
}

static COVERAGE: Mutex<Option<Coverage>> = Mutex::new(None);

/// After a dispatch of a program the stand-in follows: what it did, counted
/// per program and told once for each new outcome of one.
pub(crate) fn note(hash: &str, container: &[u8], role: Role, outcome: Result<[u32; 2], &'static str>) {
    let size = outcome.as_ref().ok().copied();
    let outcome = outcome.map(|_| ());
    let name = || variant_name(container);
    let new = COVERAGE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Coverage::default)
        .note(hash, name, role, outcome);
    if !new {
        return;
    }
    let program = name();
    match outcome {
        Ok(()) => tracing::info!(program, hash, ?role, ?size, set = ?set(), "stand-in for the indirect light: applied"),
        Err(why) => tracing::warn!(program, hash, ?role, why, "stand-in for the indirect light: skipped"),
    }
}

/// At the present of `frame` (every 256th): the coverage lines, the sum and
/// one per program.
pub(crate) fn report(frame: u64) {
    let lines = match COVERAGE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        Some(coverage) => coverage.report(frame),
        None => return,
    };
    for line in lines {
        tracing::info!(frame, "ambient coverage: {line}");
    }
}

/// `VICTORY_AMBIENT_WATCH=<seconds>` (diagnostics builds, 0: off): every that many seconds, at a present, one line
/// says what the stand-in works from and what the title's diffuse-light image holds after it: the 64x36 cells of
/// the light visible surfaces send out (mean, smallest and largest luma, how many are black, the slow mean), and an
/// 8x4 grid of the mean luma of the image the resolve program writes (R9G9B9E5, times 1000) with the share of its
/// texels that are exactly zero. FDDARK1: in a "dark" process the walls lose nearly all of their indirect light
/// (a tenth of the usual in linear light) while the window and the sun-lit parts stay; this tells whether the
/// stand-in's input is already empty (the cells), or the light is there and the picture does not take it (the image).
#[cfg(feature = "diagnostics")]
fn watch_period() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_AMBIENT_WATCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The diffuse-light image the resolve program wrote at its last dispatch (kept only while the watch is on).
#[cfg(feature = "diagnostics")]
static WATCHED: Mutex<Option<std::sync::Arc<crate::resource::HostTexture>>> = Mutex::new(None);

/// The title's diffuse-light image (a resource of the title) the resolve program writes.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_note(image: crate::object::This) {
    if watch_period() == 0 {
        return;
    }
    if let Some(copy) = crate::resource::host_copy(image) {
        *WATCHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(copy);
    }
}

/// Whether the watch looks at this present: it is on, the light has been kept, and its period passed.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_due() -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let every = watch_period();
    if every == 0 || !KEPT.load(Relaxed) {
        return false;
    }
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    if now < LAST.load(Relaxed) + every {
        return false;
    }
    LAST.store(now, Relaxed);
    true
}

/// A texel of R9G9B9E5 (red, green and blue mantissas of 9 bits, then a shared 5-bit exponent, bias 15).
#[cfg(feature = "diagnostics")]
fn e5(texel: u32) -> [f32; 3] {
    let scale = 2f32.powi((texel >> 27) as i32 - 24);
    [(texel & 511) as f32 * scale, ((texel >> 9) & 511) as f32 * scale, ((texel >> 18) & 511) as f32 * scale]
}

#[cfg(feature = "diagnostics")]
fn luma_of(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The cells' numbers: (mean luma, smallest, largest, how many are under 0.001, the slow mean's colour).
#[cfg(feature = "diagnostics")]
fn cell_stats(floats: &[f32]) -> (f32, f32, f32, u32, [f32; 3]) {
    let cells = CELLS as usize;
    let (mut sum, mut least, mut most, mut black) = (0.0f64, f32::MAX, 0.0f32, 0u32);
    for c in floats[..cells * 4].chunks_exact(4) {
        let l = luma_of([c[0], c[1], c[2]]);
        sum += f64::from(l);
        least = least.min(l);
        most = most.max(l);
        black += u32::from(l < 0.001);
    }
    let slow = &floats[cells * 4..cells * 4 + 3];
    ((sum / cells as f64) as f32, least, most, black, [slow[0], slow[1], slow[2]])
}

/// How the cells' light is spread (DAYROOM3): their median and geometric mean luma, the share of the total the brightest 5 % carry
/// (a few lit cells carrying the mean is a room with a bright gate or window), and the air's reference (the second slow mean).
#[cfg(feature = "diagnostics")]
struct CellShape {
    median: f32,
    geo: f32,
    top5_share: f32,
    air_ref: f32,
}

#[cfg(feature = "diagnostics")]
fn cell_shape(floats: &[f32]) -> CellShape {
    let cells = CELLS as usize;
    let mut lumas: Vec<f32> = floats[..cells * 4].chunks_exact(4).map(|c| luma_of([c[0], c[1], c[2]])).collect();
    lumas.sort_by(f32::total_cmp);
    let total: f64 = lumas.iter().map(|l| f64::from(*l)).sum();
    let top: f64 = lumas[cells - cells / 20..].iter().map(|l| f64::from(*l)).sum();
    let geo = (lumas.iter().map(|l| f64::from(l.max(1e-4)).ln()).sum::<f64>() / cells as f64).exp() as f32;
    let at = (2 * cells + 1) * 4;
    let air_ref = floats.get(at..at + 3).map_or(0.0, |c| luma_of([c[0], c[1], c[2]]));
    CellShape { median: lumas[cells / 2], geo, top5_share: if total > 0.0 { (top / total) as f32 } else { 0.0 }, air_ref }
}

/// The mean luma (x1000) in each cell of an 8x4 grid of `texels` (rows of `pitch` bytes, `width` x `height`), and the
/// share of the sampled texels that are exactly zero (every fourth in each direction).
#[cfg(feature = "diagnostics")]
fn image_grid(bytes: &[u8], pitch: usize, width: usize, height: usize) -> ([f32; 32], f32) {
    let (mut sum, mut count) = ([0.0f64; 32], [0u32; 32]);
    let mut zero = 0u32;
    let mut all = 0u32;
    for y in (0..height).step_by(4) {
        for x in (0..width).step_by(4) {
            let at = y * pitch + x * 4;
            let Some(word) = bytes.get(at..at + 4) else { continue };
            let texel = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            let cell = (y * 4 / height) * 8 + x * 8 / width;
            sum[cell] += f64::from(luma_of(e5(texel)));
            count[cell] += 1;
            all += 1;
            zero += u32::from(texel & 0x07ff_ffff == 0);
        }
    }
    let mut grid = [0.0f32; 32];
    for (g, (s, n)) in grid.iter_mut().zip(sum.iter().zip(count)) {
        *g = if n == 0 { 0.0 } else { (s / f64::from(n) * 1000.0) as f32 };
    }
    (grid, if all == 0 { 0.0 } else { zero as f32 / all as f32 })
}

/// The colour of the diffuse-light image (LIGHT1): the mean red, green and blue of the sampled texels (every fourth in each
/// direction), and the mean of the texels dimmer than that mean's luma (the walls and floors in the shade of a room: where the
/// estimate and what the title left meet). With the cells' slow mean it says whether the light on a surface is warm because the
/// estimate is, or cold because what the title's program left (the sky's light) has taken the channels the estimate has less of.
#[cfg(feature = "diagnostics")]
fn image_colour(bytes: &[u8], pitch: usize, width: usize, height: usize) -> ([f32; 3], [f32; 3]) {
    let texels = |each: &mut dyn FnMut([f32; 3])| {
        for y in (0..height).step_by(4) {
            for x in (0..width).step_by(4) {
                let at = y * pitch + x * 4;
                let Some(word) = bytes.get(at..at + 4) else { continue };
                each(e5(u32::from_le_bytes([word[0], word[1], word[2], word[3]])));
            }
        }
    };
    let (mut sum, mut n) = ([0.0f64; 3], 0u32);
    texels(&mut |c| {
        for i in 0..3 {
            sum[i] += f64::from(c[i]);
        }
        n += 1;
    });
    if n == 0 {
        return ([0.0; 3], [0.0; 3]);
    }
    let all = [(sum[0] / f64::from(n)) as f32, (sum[1] / f64::from(n)) as f32, (sum[2] / f64::from(n)) as f32];
    let below = luma_of(all);
    let (mut dim, mut m) = ([0.0f64; 3], 0u32);
    texels(&mut |c| {
        if luma_of(c) < below {
            for i in 0..3 {
                dim[i] += f64::from(c[i]);
            }
            m += 1;
        }
    });
    let dim = if m == 0 { all } else { [(dim[0] / f64::from(m)) as f32, (dim[1] / f64::from(m)) as f32, (dim[2] / f64::from(m)) as f32] };
    (all, dim)
}

/// Reads the cells and the image back and logs them (at a present, after the submissions ran).
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_sample(frame: u64) {
    let (Some(host), Some(pass)) = (host(), pass()) else {
        return;
    };
    let bytes = CELL_BYTES;
    if let (Some(back), Ok(list)) = (host.read_back_buffer(bytes), host.new_list()) {
        // SAFETY: an open list of ours; the cells are a buffer of ours that the passes left in the common state.
        unsafe { list.list.CopyBufferRegion(&back, 0, &pass.cells, 0, bytes) };
        list.close();
        host.execute(&[&list]);
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy finished; the mapping spans the buffer.
        let read = unsafe { back.Map(0, None, Some(&mut data)).ok().map(|()| std::slice::from_raw_parts(data.cast::<f32>(), (bytes / 4) as usize).to_vec()) };
        // SAFETY: mapped above.
        unsafe { back.Unmap(0, None) };
        if let Some(floats) = read {
            let (mean, least, most, black, slow) = cell_stats(&floats);
            let shape = cell_shape(&floats);
            let multiple = air();
            tracing::info!(
                frame,
                cells_median_luma = format_args!("{:.4}", shape.median),
                cells_geo_luma = format_args!("{:.4}", shape.geo),
                cells_top5_share = format_args!("{:.3}", shape.top5_share),
                air_ref_luma = format_args!("{:.4}", shape.air_ref),
                air_clip = air_clip(),
                air_robust = air_robust(),
                air_reach = air_reach(),
                air_ref_over_median = format_args!("{:.2}", if shape.median > 0.0 { shape.air_ref / shape.median } else { 0.0 }),
                air_bound_by_mean = format_args!("{:.4}", multiple * luma_of(slow)),
                air_bound_by_ref = format_args!("{:.4}", multiple * shape.air_ref),
                air_bound_if_median = format_args!("{:.4}", multiple * shape.median),
                cells_mean_luma = format_args!("{mean:.4}"),
                cells_least = format_args!("{least:.5}"),
                cells_most = format_args!("{most:.3}"),
                cells_black = black,
                slow_mean = format_args!("{:.4} {:.4} {:.4}", slow[0], slow[1], slow[2]),
                "ambient watch: the light the stand-in works from (64x36 cells)"
            );
        }
    }
    let copy = WATCHED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(copy) = copy else {
        return;
    };
    let texture = &copy.texture;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    if desc.Format.0 != 42 || desc.DepthOrArraySize != 1 {
        tracing::info!(frame, format = desc.Format.0, "ambient watch: the diffuse-light image is not a single R32_UINT image");
        return;
    }
    let Ok(list) = host.new_list() else {
        return;
    };
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, copy.state.load(std::sync::atomic::Ordering::Relaxed)) as i32);
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != source {
            list.list.ResourceBarrier(&[crate::host::transition(texture, state, source)]);
        }
        let read = crate::capture::read_back(&host.device, &list.list, texture);
        if state != source {
            list.list.ResourceBarrier(&[crate::host::transition(texture, source, state)]);
        }
        read
    };
    list.close();
    host.execute(&[&list]);
    let Some((buffer, footprint)) = read else {
        return;
    };
    let pitch = footprint.Footprint.RowPitch as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    let bytes = unsafe {
        let Ok(()) = buffer.Map(0, None, Some(&mut data)) else {
            return;
        };
        let held = usize::try_from(buffer.GetDesc().Width).unwrap_or(usize::MAX);
        let rows = (pitch * desc.Height as usize).min(held);
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), rows).to_vec();
        buffer.Unmap(0, None);
        bytes
    };
    let (grid, zero) = image_grid(&bytes, pitch, desc.Width as usize, desc.Height as usize);
    let (all, dim) = image_colour(&bytes, pitch, desc.Width as usize, desc.Height as usize);
    let rows: Vec<String> = grid.chunks(8).map(|r| r.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(" ")).collect();
    tracing::info!(
        frame,
        size = format_args!("{}x{}", desc.Width, desc.Height),
        zero_share = format_args!("{zero:.4}"),
        image_rgb = format_args!("{:.4} {:.4} {:.4}", all[0], all[1], all[2]),
        image_rb = format_args!("{:.2}", all[0] / all[2].max(1e-6)),
        image_dim_rgb = format_args!("{:.4} {:.4} {:.4}", dim[0], dim[1], dim[2]),
        image_dim_rb = format_args!("{:.2}", dim[0] / dim[2].max(1e-6)),
        grid = rows.join(" / "),
        "ambient watch: the diffuse-light image after the stand-in (mean luma x1000 in an 8x4 grid)"
    );
}

#[cfg(test)]
mod tests {
    use victory_shader::{ResourceType, RootType, UsedResource};

    use super::*;

    #[test]
    fn the_stand_in_is_a_floor_under_the_traced_light_only_with_the_builder_and_not_when_told_to_rest() {
        // No builder: never (the trust word stays `VICTORY_AMBIENT_TRUST`'s), whatever the variable says.
        assert!(!traced_floor(false, None));
        assert!(!traced_floor(false, Some("1")));
        assert!(!traced_floor(false, Some("0")));
        // The builder: the floor is the default; `1` says it aloud (the switch of gi3b); `0` lets it rest.
        assert!(traced_floor(true, None));
        assert!(traced_floor(true, Some("1")));
        assert!(traced_floor(true, Some("")));
        assert!(!traced_floor(true, Some("0")));
        assert!(!traced_floor(true, Some(" 0 ")));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_watch_reads_r9g9b9e5_and_the_cells() {
        // Exponent 15 and a mantissa of 256 is 0.5; zero is zero; the exponent is shared.
        assert_eq!(e5(15 << 27 | 256), [0.5, 0.0, 0.0]);
        assert_eq!(e5(16 << 27 | 256 << 9 | 128 << 18), [0.0, 1.0, 0.5]);
        assert_eq!(e5(0), [0.0; 3]);
        let mut floats = vec![0.0f32; (CELLS as usize + 1) * 4];
        for c in floats.chunks_exact_mut(4).take(CELLS as usize / 2) {
            c[..3].copy_from_slice(&[1.0, 1.0, 1.0]);
        }
        floats[CELLS as usize * 4..CELLS as usize * 4 + 3].copy_from_slice(&[0.25, 0.5, 0.75]);
        let (mean, least, most, black, slow) = cell_stats(&floats);
        assert!((mean - 0.5).abs() < 1e-6 && least == 0.0 && (most - 1.0).abs() < 1e-6);
        assert_eq!(black, CELLS as u32 / 2);
        assert_eq!(slow, [0.25, 0.5, 0.75]);
    }

    /// The shader's median by histogram and the robust clip built on it (`mean`), as a CPU model.
    fn robust_clip(lumas: &[f32], k: f32, clip: f32) -> f32 {
        const BINS: usize = 64;
        const PER_OCTAVE: f32 = 3.5;
        const LOW: f32 = 13.0;
        const FLOOR: f32 = 0.02;
        let mut hist = [0u32; BINS];
        for l in lumas {
            let l = l.max((-LOW).exp2());
            hist[(((l.log2() + LOW) * PER_OCTAVE) as i32).clamp(0, BINS as i32 - 1) as usize] += 1;
        }
        let (mut below, mut at) = (0u32, 0usize);
        for (m, h) in hist.iter().enumerate() {
            below += h;
            if u64::from(below) * 2 >= lumas.len() as u64 {
                at = m;
                break;
            }
        }
        let median = ((at as f32 + 0.5) / PER_OCTAVE - LOW).exp2();
        clip.min((k * median).max(FLOOR))
    }

    /// The air's reference: the mean of the cells, none counting for more than `clip`.
    fn reference(lumas: &[f32], clip: f32) -> f32 {
        lumas.iter().map(|l| l / (l / clip).max(1.0)).sum::<f32>() / lumas.len() as f32
    }

    /// The bound of the air in a slice of the froxel volume, as `clear_air` works it out.
    fn air_cap(air: f32, room: f32, there: f32, far: f32, reach: f32, most: f32) -> f32 {
        let there = if reach > 0.0 { there.min(reach * room) } else { there };
        (air * (room + (there - room) * far)).min(most)
    }

    #[test]
    fn the_robust_clip_keeps_a_lit_gate_from_carrying_the_room() {
        let cells = CELLS as usize;
        // A dim room (0.04, what a wall sends out) with a sunlit gate over 5 % of the picture (the cells' own clip, 20).
        let room: Vec<f32> = (0..cells).map(|i| if i < cells / 20 { 20.0 } else { 0.04 }).collect();
        let fixed = reference(&room, 20.0);
        assert!(fixed > 1.0, "{fixed}");
        let clip = robust_clip(&room, 4.0, 20.0);
        // The median bin holds 0.04 within a bin's width (a factor of 1.22); the clip is 4 times it.
        assert!((0.12..=0.22).contains(&clip), "{clip}");
        let robust = reference(&room, clip);
        assert!(robust < 0.06 && robust > 0.04, "{robust}");
        // The same gate over a quarter of the picture (a window) is not a dim room: the median is still 0.04 and the gate is
        // still bounded, which is the point (that room's light comes from the surfaces, not from the air).
        let window: Vec<f32> = (0..cells).map(|i| if i < cells / 4 { 20.0 } else { 0.04 }).collect();
        assert!(reference(&window, robust_clip(&window, 4.0, 20.0)) < 0.2);
        // A room that is bright everywhere keeps its light, and a black one is not clipped below the floor.
        let bright = vec![8.0f32; cells];
        assert_eq!(robust_clip(&bright, 4.0, 20.0), 20.0);
        assert!((reference(&bright, robust_clip(&bright, 4.0, 20.0)) - 8.0).abs() < 1e-4);
        let dark = vec![0.001f32; cells];
        assert_eq!(robust_clip(&dark, 4.0, 20.0), 0.02);
        // The fixed clip is the ceiling: a huge multiple does not lift it.
        assert_eq!(robust_clip(&bright, 64.0, 2.0), 2.0);
    }

    #[test]
    fn the_reach_caps_what_the_surface_seen_lends_the_air() {
        // Nothing set: toward the gate the bound is the gate's light times the multiple, at the far end of the volume.
        assert!((air_cap(1.5, 0.05, 20.0, 1.0, 0.0, f32::MAX) - 30.0).abs() < 1e-3);
        // A reach of 3 times the room: 1.5 x 0.15 at the far end, and no change where the surface seen is dim.
        assert!((air_cap(1.5, 0.05, 20.0, 1.0, 3.0, f32::MAX) - 0.225).abs() < 1e-6);
        assert!((air_cap(1.5, 0.05, 0.08, 1.0, 3.0, f32::MAX) - 0.12).abs() < 1e-6);
        // At the near end the bound is the room's reference alone, with or without the reach.
        assert_eq!(air_cap(1.5, 0.05, 20.0, 0.0, 3.0, f32::MAX), air_cap(1.5, 0.05, 20.0, 0.0, 0.0, f32::MAX));
        // The cap of the title's `max:` still applies.
        assert_eq!(air_cap(1.5, 0.05, 20.0, 1.0, 0.0, 2.0), 2.0);
    }

    /// The model above is the shader's: its constants and its lines.
    #[test]
    fn the_robust_clip_and_the_reach_are_in_the_shader_as_modelled() {
        for text in ["#define BINS 64", "#define BINS_PER_OCTAVE 3.5", "#define ROBUST_LOW 13.0", "#define ROBUST_FLOOR 0.02"] {
            assert!(SOURCE.contains(text), "{text}");
        }
        assert!(SOURCE.contains("clip = min(clip, max(air_robust * median, ROBUST_FLOOR));"));
        assert!(SOURCE.contains("sum2 += c / max(1.0, dot(c, LUMA) / clip);"));
        assert!(SOURCE.contains("if (air_reach > 0.0) there = min(there, air_reach * room);"));
        assert!(SOURCE.contains("float cap = min(air * lerp(room, there, far), air_max);"));
        // Both are off unless asked for (and the default clip is the cells' own).
        assert_eq!((parse_air_robust(None), parse_air_reach(None)), (0.0, 0.0));
    }

    #[test]
    fn the_robust_multiple_and_the_reach_are_numbers_from_half_to_sixty_four() {
        for parse in [parse_air_robust, parse_air_reach] {
            assert_eq!(parse(Some("4")), 4.0);
            assert_eq!(parse(Some(" 0.5 ")), 0.5);
            assert_eq!(parse(Some("64")), 64.0);
            for odd in ["", "0", "0.4", "-1", "65", "nan", "inf", "x"] {
                assert_eq!(parse(Some(odd)), 0.0, "{odd:?}");
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_watch_tells_a_few_bright_cells_from_a_bright_room() {
        let cells = CELLS as usize;
        let mut floats = vec![0.0f32; (cells * 2 + 2) * 4];
        // 5 % of the cells at luma 20, the rest at 0.05: the mean is about 1, the median 0.05, the top 5 % carry 95 % of the light.
        for (i, c) in floats.chunks_exact_mut(4).take(cells).enumerate() {
            let l = if i < cells / 20 { 20.0 } else { 0.05 };
            c[..3].copy_from_slice(&[l, l, l]);
        }
        floats[(2 * cells + 1) * 4..(2 * cells + 1) * 4 + 3].copy_from_slice(&[0.15, 0.15, 0.15]);
        let shape = cell_shape(&floats);
        assert!((shape.median - 0.05).abs() < 1e-5 && shape.top5_share > 0.9 && shape.geo < 0.2 && (shape.air_ref - 0.15).abs() < 1e-5);
        // A uniformly bright room is not a few bright cells.
        for c in floats.chunks_exact_mut(4).take(cells) {
            c[..3].copy_from_slice(&[1.0, 1.0, 1.0]);
        }
        let even = cell_shape(&floats);
        assert!((even.top5_share - 0.05).abs() < 1e-3 && (even.geo - 1.0).abs() < 1e-4);
    }

    #[test]
    fn the_air_clip_is_a_luma_from_a_twentieth_up_to_a_thousand() {
        assert_eq!(parse_air_clip(None), 20.0);
        assert_eq!(parse_air_clip(Some("2")), 2.0);
        assert_eq!(parse_air_clip(Some(" 0.05 ")), 0.05);
        for odd in ["", "0", "0.01", "-1", "1001", "nan", "inf", "x"] {
            assert_eq!(parse_air_clip(Some(odd)), 20.0, "{odd:?}");
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_watch_reads_the_colour_of_the_light_image_and_of_its_dim_half() {
        // R9G9B9E5 with exponent 24 (scale 1): a texel of the mantissas r, g, b.
        let texel = |r: u32, g: u32, b: u32| (r | (g << 9) | (b << 18) | (24 << 27)).to_le_bytes();
        // 8x4 texels in rows of 8: four bright warm ones (400, 300, 100) in the first row at x 0 and 4 (every fourth is sampled),
        // the rest dim and cold (10, 10, 20).
        let mut bytes = Vec::new();
        for y in 0..4 {
            for x in 0..8 {
                bytes.extend_from_slice(&if y == 0 && x % 4 == 0 { texel(400, 300, 100) } else { texel(10, 10, 20) });
            }
        }
        let (all, dim) = image_colour(&bytes, 32, 8, 4);
        // Sampled: (0,0) and (4,0) bright, nothing else in the rows 0 and 4 (height 4: only y = 0).
        assert!((all[0] - 400.0).abs() < 1.0 && (all[2] - 100.0).abs() < 1.0, "{all:?}");
        // All sampled texels are the bright ones here: the dim half is empty and falls back to the mean.
        assert_eq!(dim, all);
        // With a dim texel among the sampled ones the dim mean is theirs.
        let mut bytes = Vec::new();
        for x in 0..8 {
            bytes.extend_from_slice(&if x == 0 { texel(400, 300, 100) } else { texel(10, 10, 20) });
        }
        let (all, dim) = image_colour(&bytes, 32, 8, 1);
        assert!(all[0] > dim[0]);
        assert!((dim[0] - 10.0).abs() < 0.5 && (dim[2] - 20.0).abs() < 0.5, "{dim:?}");
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_watch_grid_is_the_mean_luma_by_cell_and_counts_zero_texels() {
        // 64x32 texels, the left half "1.0" in every channel (exponent 16, mantissa 256), the right half zero.
        let one = 16u32 << 27 | 256 | 256 << 9 | 256 << 18;
        let (width, height) = (64usize, 32usize);
        let mut bytes = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width / 2 {
                let at = (y * width + x) * 4;
                bytes[at..at + 4].copy_from_slice(&one.to_le_bytes());
            }
        }
        let (grid, zero) = image_grid(&bytes, width * 4, width, height);
        for row in 0..4 {
            for column in 0..8 {
                let want = if column < 4 { 1000.0 } else { 0.0 };
                assert!((grid[row * 8 + column] - want).abs() < 1.0, "row {row} column {column}: {}", grid[row * 8 + column]);
            }
        }
        assert!((zero - 0.5).abs() < 1e-6);
    }

    #[test]
    fn the_gain_is_a_positive_multiple_or_nothing() {
        assert_eq!(parse_gain(None), 1.6);
        assert_eq!(parse_gain(Some("1")), 1.0);
        assert_eq!(parse_gain(Some("1.5")), 1.5);
        assert_eq!(parse_gain(Some(" 0.5 ")), 0.5);
        assert_eq!(parse_gain(Some("16")), 16.0);
        for odd in ["", "0", "-1", "17", "nan", "inf", "more"] {
            assert_eq!(parse_gain(Some(odd)), 1.6, "{odd:?}");
        }
    }

    #[test]
    fn the_air_setting_has_a_multiple_and_a_most() {
        assert_eq!(air_setting(""), (0.0, f32::MAX));
        assert_eq!(air_setting("1.5"), (1.5, f32::MAX));
        assert_eq!(air_setting("1.5,max:4"), (1.5, 4.0));
        assert_eq!(air_setting(" 0.5 , max: 0.25 "), (0.5, 0.25));
        assert_eq!(air_setting("off,max:3"), (0.0, 3.0));
        assert_eq!(air_setting("1,max:-2"), (1.0, f32::MAX));
    }

    #[test]
    fn the_air_multiple_reads_as_the_setting_and_unset_is_the_built_in() {
        assert_eq!(parse_air(None), 1.5);
        assert_eq!(parse_air(Some("0")), 0.0);
        assert_eq!(parse_air(Some("3")), 3.0);
        assert_eq!(parse_air(Some("2.5,max:4")), 2.5);
        assert_eq!(parse_air(Some("off")), 0.0);
    }

    #[test]
    fn the_direction_is_a_weight_from_zero_or_the_built_in() {
        assert_eq!(parse_direction(None), 1.2);
        assert_eq!(parse_direction(Some("0")), 0.0);
        assert_eq!(parse_direction(Some(" 2.4 ")), 2.4);
        assert_eq!(parse_direction(Some("8")), 8.0);
        for odd in ["", "-1", "8.5", "nan", "inf", "more"] {
            assert_eq!(parse_direction(Some(odd)), 1.2, "{odd:?}");
        }
    }

    #[test]
    fn the_sun_bounce_is_a_strength_from_zero_to_four_or_off() {
        assert_eq!(parse_sun_bounce(None), 0.0);
        assert_eq!(parse_sun_bounce(Some("1")), 1.0);
        assert_eq!(parse_sun_bounce(Some(" 2.5 ")), 2.5);
        assert_eq!(parse_sun_bounce(Some("4")), 4.0);
        assert_eq!(parse_sun_bounce(Some("0")), 0.0);
        for odd in ["", "-1", "4.5", "nan", "inf", "warm"] {
            assert_eq!(parse_sun_bounce(Some(odd)), 0.0, "{odd:?}");
        }
    }

    /// The lobe as the raise pass has it, on the CPU: `sun` the strength, `share` the part of the point's surroundings the
    /// lit cells cover, `lit` their mean light, `toward` the mean unit direction to them, `n` the surface's normal, `all` the
    /// estimate before the lobe. The light the lobe adds.
    fn lobe(sun: f32, share: f32, lit: [f32; 3], toward: [f32; 3], n: [f32; 3], all: [f32; 3]) -> [f32; 3] {
        if sun <= 0.0 {
            return [0.0; 3];
        }
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let smooth = |from: f32, to: f32, x: f32| {
            let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let gate = smooth(SUN_SHARE_FROM, SUN_SHARE_TO, share);
        let length = dot(toward, toward).sqrt();
        let facing = if length > 0.05 { dot(n, toward) / length } else { 0.0 };
        let shape = (0.5 + 0.5 * facing).clamp(0.0, 1.0);
        let l = luma(lit);
        let want = sun * gate * shape * share * l;
        let most = SUN_CAP * luma(all);
        let b = want.min(most);
        let k = b / l.max(1e-6);
        [lit[0] * k, lit[1] * k, lit[2] * k]
    }

    const SUNSET: [f32; 3] = [20.0, 12.0, 5.0];
    const ROOM: [f32; 3] = [4.0, 3.0, 2.5];
    /// A wall in the window's plane facing the eye (view space: z away), the lit cells to its side and a little beyond.
    const WALL: [f32; 3] = [0.0, 0.0, -1.0];
    const TO_WINDOW: [f32; 3] = [0.9, 0.1, 0.42];

    fn luma3(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    #[test]
    fn the_sun_bounce_adds_nothing_when_off_and_nothing_for_a_small_lit_area() {
        assert_eq!(lobe(0.0, 0.4, SUNSET, TO_WINDOW, WALL, ROOM), [0.0; 3]);
        // A lit gate or a lamp in a dark hall: the lit cells cover a twentieth of the surroundings, or the edge of the ramp.
        for share in [0.0, 0.02, 0.05, SUN_SHARE_FROM] {
            assert_eq!(lobe(4.0, share, SUNSET, TO_WINDOW, WALL, ROOM), [0.0; 3], "{share}");
        }
        assert!(luma3(lobe(1.0, SUN_SHARE_TO, SUNSET, TO_WINDOW, WALL, ROOM)) > 0.0);
    }

    #[test]
    fn the_sun_bounce_is_never_more_than_a_part_of_the_estimate() {
        for sun in [0.5, 1.0, 4.0] {
            for share in [0.1, 0.25, 0.5, 1.0] {
                let b = lobe(sun, share, SUNSET, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], ROOM);
                assert!(luma3(b) <= SUN_CAP * luma3(ROOM) * 1.0001, "{sun} {share}: {}", luma3(b));
            }
        }
        // At the cap it is the cap; below it, it grows with the strength.
        let one = luma3(lobe(0.25, 0.25, SUNSET, TO_WINDOW, WALL, ROOM));
        let two = luma3(lobe(0.5, 0.25, SUNSET, TO_WINDOW, WALL, ROOM));
        assert!(one > 0.0 && (two / one - 2.0).abs() < 1e-3 || two == SUN_CAP * luma3(ROOM));
    }

    #[test]
    fn the_sun_bounce_favours_surfaces_that_face_the_lit_area_and_still_lights_a_wall_in_its_plane() {
        let toward = [0.0, 0.0, 1.0];
        let facing = luma3(lobe(0.2, 0.3, SUNSET, toward, [0.0, 0.0, 1.0], ROOM));
        let plane = luma3(lobe(0.2, 0.3, SUNSET, toward, [1.0, 0.0, 0.0], ROOM));
        let away = luma3(lobe(0.2, 0.3, SUNSET, toward, [0.0, 0.0, -1.0], ROOM));
        assert!(facing > 0.0 && (plane / facing - 0.5).abs() < 1e-4, "{facing} {plane}");
        assert_eq!(away, 0.0);
        // The wall of the cell: half the light of a surface that looks straight at the window, a little less than that.
        let wall = luma3(lobe(0.2, 0.3, SUNSET, TO_WINDOW, WALL, ROOM));
        assert!(wall > 0.0 && wall < facing);
    }

    #[test]
    fn the_sun_bounce_has_the_colour_of_the_lit_cells_and_rises_toward_a_larger_lit_area() {
        let b = lobe(0.3, 0.3, SUNSET, TO_WINDOW, WALL, ROOM);
        assert!(b[0] > b[1] && b[1] > b[2]);
        assert!(((b[0] / b[1]) / (SUNSET[0] / SUNSET[1]) - 1.0).abs() < 1e-4 && ((b[1] / b[2]) / (SUNSET[1] / SUNSET[2]) - 1.0).abs() < 1e-4);
        // Near the window the lit cells cover more of the surroundings than a wall's far end: more light, never less.
        let mut last = 0.0;
        for share in [0.1, 0.15, 0.2, 0.25, 0.4] {
            let now = luma3(lobe(0.3, share, SUNSET, TO_WINDOW, WALL, ROOM));
            assert!(now > last, "{share}");
            last = now;
        }
    }

    /// The pass and the CPU model share the constants, and the points' buffer is as many float4s as the pass strides.
    #[test]
    fn the_sun_bounce_pass_has_the_constants_of_the_model() {
        for (name, value) in [("SUN_SHARE_FROM", SUN_SHARE_FROM), ("SUN_SHARE_TO", SUN_SHARE_TO), ("SUN_CAP", SUN_CAP), ("SUN_LIT_SPAN", SUN_LIT_SPAN)] {
            assert!(SOURCE.contains(&format!("#define {name} {value}
")), "{name}");
        }
        assert!(SOURCE.contains("#define STRIDE 5
"));
        assert_eq!(POINT_BYTES, 160 * 90 * 5 * 16);
    }

    /// With the switch off (the default, and the stand-in runs by default) the passes do what they did before it: the lit
    /// cells are summed in the gather loop, and their numbers read in the raise pass, only behind a test of the strength.
    #[test]
    fn the_sun_bounce_costs_the_passes_nothing_while_it_is_off() {
        let gather = SOURCE.split("void gather(").nth(1).and_then(|t| t.split("#endif").next()).unwrap();
        let (outside, inside) = gather.split_once("if (bounce) {").expect("the lit cells are summed behind the test");
        assert!(gather.contains("bool bounce = sun > 0.0 || tint > 0.0;"));
        // Nothing of the lit cells is accumulated before the test, and all of it is inside the braces that follow.
        assert!(!outside.contains("lit_w +=") && !outside.contains("lit_c +=") && !outside.contains("lit_d +="));
        let block = inside.split("\n        }\n").next().unwrap();
        for sum in ["lit_w += w * s;", "lit_c += w * s * L;", "lit_d += w * s * dir;"] {
            assert!(block.contains(sum), "{sum}");
        }
        let raise = SOURCE.split("void raise(").nth(1).unwrap();
        let (before, after) = raise.split_once("if (sun > 0.0 || tint > 0.0) {\n            sl += ").expect("the lit cells' points are read behind the test");
        assert!(!before.contains("sl += ") && !before.contains("sd += "));
        assert!(after.starts_with("w * points[at0 + 3];\n            sd += w * points[at0 + 4].xyz;\n        }"));
    }

    /// The constants the passes take are the 20 the root signature and the cbuffer have.
    #[test]
    fn the_constants_of_the_passes_are_as_many_as_the_shader_has() {
        assert!(SOURCE.contains("num32BitConstants=20"));
        let fields = SOURCE.split("cbuffer Set : register(b0) {").nth(1).and_then(|t| t.split("};").next()).unwrap();
        assert_eq!(fields.matches(';').count(), 20);
    }

    #[test]
    fn the_tint_is_a_share_from_zero_to_two_or_off_and_the_warmth_from_zero_to_one_or_the_lit_cells() {
        assert_eq!(parse_tint(None), 0.0);
        assert_eq!(parse_tint(Some("1")), 1.0);
        assert_eq!(parse_tint(Some(" 0.5 ")), 0.5);
        assert_eq!(parse_tint(Some("2")), 2.0);
        for odd in ["", "-0.1", "2.1", "nan", "inf", "warm"] {
            assert_eq!(parse_tint(Some(odd)), 0.0, "{odd:?}");
        }
        assert_eq!(parse_warm(None), -1.0);
        assert_eq!(parse_warm(Some("0")), 0.0);
        assert_eq!(parse_warm(Some("0.7")), 0.7);
        assert_eq!(parse_warm(Some("1")), 1.0);
        for odd in ["", "-0.1", "1.1", "nan", "hot"] {
            assert_eq!(parse_warm(Some(odd)), -1.0, "{odd:?}");
        }
    }

    /// The tint as the raise pass has it, on the CPU: `found` the estimate, `lit` the lit cells' mean light, `gate` the lobe's
    /// share gate (0 to 1), `warm` the warmth (-1: the lit cells' own colour). The estimate with its colour turned and its luma kept.
    fn tinted(found: [f32; 3], lit: [f32; 3], gate: f32, tint: f32, warm: f32) -> [f32; 3] {
        if tint <= 0.0 {
            return found;
        }
        let unit = |c: [f32; 3]| {
            let l = luma3(c).max(1e-6);
            [c[0] / l, c[1] / l, c[2] / l]
        };
        let target = unit(if warm >= 0.0 { [1.0, 1.0 - WARM_GREEN * warm, 1.0 - WARM_BLUE * warm] } else { lit });
        let was = luma3(found);
        let have = [found[0] / was.max(1e-6), found[1] / was.max(1e-6), found[2] / was.max(1e-6)];
        let mut turned = [0.0f32; 3];
        for i in 0..3 {
            turned[i] = (have[i] + tint * gate * (target[i] - have[i])).clamp(have[i] / TINT_SPAN, have[i] * TINT_SPAN);
        }
        let l = luma3(turned).max(1e-6);
        [turned[0] / l * was, turned[1] / l * was, turned[2] / l * was]
    }

    #[test]
    fn the_tint_keeps_the_luma_and_changes_nothing_when_off_or_gated_out() {
        let grey = [0.4, 0.4, 0.4];
        assert_eq!(tinted(grey, SUNSET, 1.0, 0.0, -1.0), grey);
        // No lit area (the gate is 0): the colour stays.
        let none = tinted(grey, SUNSET, 0.0, 1.0, -1.0);
        for i in 0..3 {
            assert!((none[i] - grey[i]).abs() < 1e-5, "{none:?}");
        }
        for tint in [0.25, 0.5, 1.0, 2.0] {
            for warm in [-1.0, 0.0, 0.3, 1.0] {
                for gate in [0.3, 1.0] {
                    let out = tinted(ROOM, SUNSET, gate, tint, warm);
                    assert!((luma3(out) - luma3(ROOM)).abs() < 1e-4 * luma3(ROOM), "{tint} {warm} {gate}: {out:?}");
                    assert!(out.iter().all(|c| c.is_finite() && *c >= 0.0));
                }
            }
        }
        // A black estimate stays black.
        assert_eq!(tinted([0.0; 3], SUNSET, 1.0, 1.0, 1.0), [0.0; 3]);
    }

    #[test]
    fn the_tint_turns_a_grey_estimate_toward_the_lit_cells_and_the_warm_colour() {
        let grey = [0.4, 0.4, 0.4];
        let rb = |c: [f32; 3]| c[0] / c[2];
        let mut last = rb(grey);
        for tint in [0.25, 0.5, 0.75, 1.0] {
            let now = rb(tinted(grey, SUNSET, 1.0, tint, -1.0));
            assert!(now > last, "{tint}");
            last = now;
        }
        // Full: the lit cells' colour (inside the channel span).
        let full = tinted(grey, SUNSET, 1.0, 1.0, -1.0);
        assert!((rb(full) / rb(SUNSET) - 1.0).abs() < 0.02, "{full:?}");
        // The warm colour: red, green, blue in that order, and warmer with the warmth.
        let w = tinted(grey, SUNSET, 1.0, 1.0, 1.0);
        assert!(w[0] > w[1] && w[1] > w[2], "{w:?}");
        assert!(rb(tinted(grey, SUNSET, 1.0, 1.0, 1.0)) > rb(tinted(grey, SUNSET, 1.0, 1.0, 0.5)));
        // A channel never moves by more than the span before the luma is put back: a grey estimate turned by two at the most
        // extreme lit colour stays within the span between its channels.
        let extreme = tinted(grey, [30.0, 1.0, 0.01], 1.0, 2.0, -1.0);
        assert!(rb(extreme) <= TINT_SPAN * TINT_SPAN * 1.0001, "{extreme:?}");
    }

    /// The pass and the CPU model share the constants of the tint.
    #[test]
    fn the_tint_pass_has_the_constants_of_the_model() {
        for (name, value) in [("TINT_SPAN", TINT_SPAN), ("WARM_GREEN", WARM_GREEN), ("WARM_BLUE", WARM_BLUE)] {
            assert!(SOURCE.contains(&format!("#define {name} {value:?}")), "{name}");
        }
        assert!(SOURCE.contains("1.0 - WARM_GREEN * warm, 1.0 - WARM_BLUE * warm"));
    }

    /// With the tint off (the default) the raise pass does what it did before it: the colour is turned only behind a test of it.
    #[test]
    fn the_tint_costs_the_raise_pass_nothing_while_it_is_off() {
        let raise = SOURCE.split("void raise(").nth(1).unwrap();
        let (before, inside) = raise.split_once("if (tint > 0.0) {").expect("the colour is turned behind the test");
        assert!(!before.contains("TINT_SPAN") && !before.contains("WARM_GREEN"));
        let block = inside.split("\n    }\n").next().unwrap();
        assert!(block.contains("TINT_SPAN") && block.contains("WARM_BLUE"));
    }

    /// What the executable alone is set to (`crate::defaults`) reads as the launcher's text did.
    #[test]
    fn the_built_in_settings_read_as_the_launchers_did() {
        assert_eq!(air_setting(crate::defaults::default_of("VICTORY_AMBIENT_AIR").unwrap()), (1.5, f32::MAX));
        assert_eq!(parse(crate::defaults::default_of("VICTORY_AMBIENT").unwrap()), Set::Estimate(0.8, 0.0));
    }

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse(" 2.0 "), Set::Estimate(2.0, 0.0));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:0.4,floor:0.1"), Set::Constant(0.4));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse("constant:"), Set::Off);
        assert_eq!(parse("floor:0.1"), Set::Off);
    }

    #[test]
    fn trust_in_what_the_program_left() {
        assert_eq!(parse_trust(""), 4.0);
        assert_eq!(parse_trust("0"), 0.0);
        assert_eq!(parse_trust(" 1.5 "), 1.5);
        assert_eq!(parse_trust("-1"), 4.0);
        assert_eq!(parse_trust("nan"), 4.0);
        assert_eq!(parse_trust("1000"), 4.0);
        assert_eq!(parse_trust("x"), 4.0);
    }

    #[test]
    fn trust_through_the_ab_reads_the_text_or_the_default() {
        // The unset variable (phase A of an A/B) is the built-in 4; `VICTORY_AB=12,VICTORY_AMBIENT_TRUST=0` names 0 for B.
        assert_eq!(parse_trust_text(None), 4.0);
        assert_eq!(parse_trust_text(Some("0")), 0.0);
        assert_eq!(parse_trust_text(Some("1")), 1.0);
        assert_eq!(parse_trust_text(Some("junk")), 4.0);
    }

    #[test]
    fn settings_with_a_floor() {
        assert_eq!(parse("0.8,floor:0.1"), Set::Estimate(0.8, 0.1));
        assert_eq!(parse("0.8, floor: 0.25"), Set::Estimate(0.8, 0.25));
        // A floor that is not a positive number is no floor.
        assert_eq!(parse("0.8,floor:-1"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("0.8,floor:x"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("0.8,other"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("0,floor:0.1"), Set::Off);
    }

    fn used(kind: ResourceType, root: RootType, slot: u8, offset: u32, register: u32) -> UsedResource {
        UsedResource { kind, root, table_offset_dwords: offset, lower_bound: register, stride: 4, dwords: 8, user_data: slot, slot }
    }

    /// A program's resources, the way the title's variants differ: the same
    /// registers, at the places their tables give them.
    fn variant(image_at: u32, depth_at: u32, extra: &[UsedResource]) -> Vec<UsedResource> {
        let mut list = vec![
            used(ResourceType::Srv, RootType::Table, 0, 8, 7),
            used(ResourceType::Srv, RootType::Table, 0, depth_at, DEPTH_REGISTER),
            used(ResourceType::Uav, RootType::Table, 1, 128, LIGHT_REGISTER + 1),
            used(ResourceType::Uav, RootType::Table, 1, image_at, LIGHT_REGISTER),
            // Another kind at the same register number is no match.
            used(ResourceType::Cbv, RootType::Table, 1, 300, LIGHT_REGISTER),
            used(ResourceType::Srv, RootType::Table, 1, 301, LIGHT_REGISTER),
        ];
        list.extend_from_slice(extra);
        list
    }

    #[test]
    fn places_follow_the_registers_of_each_variant() {
        let one = places(Role::Resolve, &variant(176, 464, &[])).unwrap();
        assert_eq!(one, Places { image: (1, 176), depth: (0, 464) });
        // The same registers, at other places in the table.
        let other = places(Role::Resolve, &variant(184, 480, &[])).unwrap();
        assert_eq!(other, Places { image: (1, 184), depth: (0, 480) });
    }

    #[test]
    fn places_of_the_other_roles_are_their_image_alone() {
        let list = [
            used(ResourceType::Uav, RootType::Table, 1, 16, RADIANCE_REGISTER),
            used(ResourceType::Uav, RootType::Table, 1, 32, AIR_REGISTER),
        ];
        assert_eq!(places(Role::Radiance, &list).unwrap(), Places { image: (1, 16), depth: (1, 16) });
        assert_eq!(places(Role::Air, &list).unwrap(), Places { image: (1, 32), depth: (1, 32) });
    }

    #[test]
    fn places_say_what_is_missing() {
        let no_image: Vec<_> = variant(176, 464, &[]).into_iter().filter(|u| !(u.kind == ResourceType::Uav && u.lower_bound == LIGHT_REGISTER)).collect();
        assert!(places(Role::Resolve, &no_image).unwrap_err().contains("no image"));
        let no_depth: Vec<_> = variant(176, 464, &[]).into_iter().filter(|u| u.lower_bound != DEPTH_REGISTER).collect();
        assert!(places(Role::Resolve, &no_depth).unwrap_err().contains("no depth"));
        // The depth is not needed by the roles that have no depth.
        assert!(places(Role::Radiance, &no_depth).unwrap_err().contains("no image"));
        let twice = variant(176, 464, &[used(ResourceType::Uav, RootType::Table, 1, 192, LIGHT_REGISTER)]);
        assert!(places(Role::Resolve, &twice).unwrap_err().contains("two images"));
        let root_view = [used(ResourceType::Uav, RootType::Descriptor, 3, 0, RADIANCE_REGISTER)];
        assert!(places(Role::Radiance, &root_view).unwrap_err().contains("table"));
    }

    #[test]
    fn names_of_programs() {
        assert_eq!(variant_name(b"\0\0CS_ScreenProbes_TemporalResolve_CB_a1c765aa_Wrapped\0rest"), "CS_ScreenProbes_TemporalResolve_CB_a1c765aa_Wrapped");
        assert_eq!(variant_name(b"x CS_CacheScreenSpaceRadiance_ab12 y"), "CS_CacheScreenSpaceRadiance_ab12");
        assert_eq!(variant_name(b"nothing"), "");
        assert_eq!(variant_name(b"CS_ScreenProbes_TemporalResolve"), "CS_ScreenProbes_TemporalResolve");
    }

    #[test]
    fn coverage_counts_per_program_and_tells_each_outcome_once() {
        let mut c = Coverage::default();
        let name = || String::from("program");
        // The first outcome of a program is new, the same again is not.
        assert!(c.note("aa", name, Role::Resolve, Err("not kept yet")));
        assert!(!c.note("aa", name, Role::Resolve, Err("not kept yet")));
        assert!(c.note("aa", name, Role::Resolve, Ok(())));
        assert!(!c.note("aa", name, Role::Resolve, Ok(())));
        // Another program has its own.
        assert!(c.note("bb", name, Role::Resolve, Err("no image at the register it writes")));
        assert!(c.note("cc", name, Role::Radiance, Ok(())));
        let lines = c.report(256);
        assert_eq!(lines.len(), 4);
        assert!(lines[0].starts_with("3 programs seen; 3 dispatches raised, 3 not, in 256 frames"));
        assert!(lines[1].contains("(aa): applied 2 of 4 dispatches in 256 frames, 2 of 4 so far; skipped 2: not kept yet;"));
        assert!(lines[2].contains("(bb): applied 0 of 1") && lines[2].contains("no image at the register it writes"));
        assert!(lines[3].contains("Radiance") && lines[3].contains("applied 1 of 1"));
        // The counts start again; the totals and what was told do not.
        assert!(!c.note("aa", name, Role::Resolve, Ok(())));
        let lines = c.report(512);
        assert!(lines[0].starts_with("3 programs seen; 1 dispatches raised, 0 not, in 256 frames"));
        assert!(lines[1].contains("applied 1 of 1 dispatches in 256 frames, 3 of 5 so far;"));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}

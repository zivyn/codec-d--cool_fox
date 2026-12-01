//! `VICTORY_DLSS_WARM`: what DLSS and DLSS Frame Generation make at their first use, made while the title loads.
//!
//! The title's first 3D frame is its worst one (2.2 to 8 s in 38 of 38 opening-cutscene runs of 2026-12-01), and the first upscale
//! dispatch and the first frame generation switch-on are in it: `slDLSSGetOptimalSettings`, the options, and the first
//! `slEvaluateFeature` of DLSS (which makes the NGX feature, CUDA's start and the model's load inside the title's list translation)
//! on a thread that translates, then `slDLSSGSetOptions(on)` and the first present with frame generation on, on the lane. The
//! boot before it is bound by loading (about 100 s of it after the title made its upscaler) and the card and the CPU idle.
//!
//! **What is done, and when.** The title makes its FidelityFX upscaler at its start (`ffxCreateContext`, 5 s into a run) with the
//! flags and the largest render and output sizes it will upscale with ([`created`], from `victory_hle::modules::fidelityfx`):
//! those are the first dispatch's exactly (1280x720 to 1920x1080, HDR, inverted depth, auto exposure in the runs of
//! 2026-12-01), so nothing is guessed. Then:
//!
//! - `sr` (Super Resolution): a helper thread (`victory-dlss-warm`) records a DLSS evaluation on stand-in textures of those sizes
//!   with [`super::record`] (the code the title's upscaling runs, so the optimal sizes, the options and the feature are those of the
//!   real one), runs it on the card, waits for it and lets the stand-ins go. The DLSS feature stays made for the viewport. Streamline
//!   calls are serialised with the present's by the same lock as always ([`super::CALLS`]); the thread starts nothing while the
//!   title has upscaled already, or DLSS is given up.
//! - `fg` (Frame Generation): at the next present, on the presenting thread (Streamline's rule: frame generation's options are
//!   given on the thread that presents), the options are given with frame generation OFF and its resources kept
//!   (`DLSSG_RETAIN_RESOURCES_WHEN_OFF`, the fields the real switch-on gives), then `slAllocateResources` of frame generation
//!   makes its memory. It stays off until the title's first upscaling, as before; the switch-on then changes the mode only.
//!   What the library answers is said; a library that has no `slAllocateResources`, or answers an error, leaves what was (the
//!   first use then makes it, as without the switch).
//!
//! **What comes of a mismatch.** [`first_real`] compares what the first real upscaling asks (DLSS mode, output size, the flags
//! that change the feature's creation) with what the warm start made and says whether the feature was reused or is made again
//! (the fallback, today's behaviour: the same cost as without the switch plus the memory the warm start held until then).
//! The title's upscaler destroyed ([`lost`]) frees DLSS's resources (`slFreeResources`), the warm feature with them.
//!
//! **Memory.** The stand-in textures (about 7 + 4 + 4 + 17 MB at 1280x720 to 1920x1080) are made and freed within the job. What stays
//! is the feature's (the budget keeps 94 MB for DLSS Super Resolution and 268 MB for frame generation at 1080p, Streamline's
//! estimate) and is said as the system counts it before and after, with [`super::budget`] told it is held.
//!
//! Off unless `VICTORY_DLSS_WARM` is `1` (both), `sr` or `fg`. A process pair, not live: read once.

use std::sync::atomic::{AtomicU8, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;

use super::steps::step;
use super::{abi, plan};

/// What `VICTORY_DLSS_WARM` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct Ask {
    pub(super) sr: bool,
    pub(super) fg: bool,
}

impl Ask {
    /// `1`, `on`, `both`, `all`: both; `sr`; `fg`; anything else (`0`, unset): none.
    pub(super) fn parse(value: Option<&str>) -> Ask {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "both" | "all" | "true" | "yes") => Ask { sr: true, fg: true },
            Some("sr") => Ask { sr: true, fg: false },
            Some("fg") => Ask { sr: false, fg: true },
            _ => Ask::default(),
        }
    }

    fn any(self) -> bool {
        self.sr || self.fg
    }
}

fn ask() -> Ask {
    static ASK: OnceLock<Ask> = OnceLock::new();
    *ASK.get_or_init(|| {
        let ask = Ask::parse(std::env::var("VICTORY_DLSS_WARM").ok().as_deref());
        if ask.any() {
            tracing::info!(sr = ask.sr, fg = ask.fg, "VICTORY_DLSS_WARM: what DLSS and frame generation make at their first use is made while the title loads");
        }
        ask
    })
}

/// Where one warm step stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    /// Nothing asked yet (or the switch is off).
    Idle = 0,
    /// Waiting for the place that does it (frame generation: the next present).
    Pending = 1,
    Running = 2,
    /// Made.
    Done = 3,
    /// Not made (why is in the log); the first use makes it as it always did.
    Failed = 4,
    /// Made, then freed with the title's upscaler.
    Lost = 5,
}

impl Stage {
    fn of(n: u8) -> Stage {
        match n {
            1 => Stage::Pending,
            2 => Stage::Running,
            3 => Stage::Done,
            4 => Stage::Failed,
            5 => Stage::Lost,
            _ => Stage::Idle,
        }
    }
}

/// One step's stage; moves forward only.
pub(super) struct Machine(AtomicU8);

impl Machine {
    pub(super) const fn new() -> Machine {
        Machine(AtomicU8::new(Stage::Idle as u8))
    }

    pub(super) fn stage(&self) -> Stage {
        Stage::of(self.0.load(Acquire))
    }

    /// `Idle` to `to`, once: whether this call moved it.
    pub(super) fn claim(&self, to: Stage) -> bool {
        self.0.compare_exchange(Stage::Idle as u8, to as u8, AcqRel, Acquire).is_ok()
    }

    /// `from` to `to`: whether this call moved it.
    pub(super) fn advance(&self, from: Stage, to: Stage) -> bool {
        self.0.compare_exchange(from as u8, to as u8, AcqRel, Acquire).is_ok()
    }

    /// A `Running` step ends, made or not.
    pub(super) fn finish(&self, made: bool) {
        self.advance(Stage::Running, if made { Stage::Done } else { Stage::Failed });
    }
}

static SR: Machine = Machine::new();
static FG: Machine = Machine::new();

/// What a DLSS feature is made for: the parts of a use that decide whether the feature made before serves it (Streamline's DLSS
/// plugin makes the NGX feature again when the mode, the output size or the flags of its creation change).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) mode: u32,
    pub(super) render: [u32; 2],
    pub(super) output: [u32; 2],
    pub(super) hdr: bool,
    pub(super) depth_inverted: bool,
    pub(super) auto_exposure: bool,
    pub(super) display_motion_vectors: bool,
}

impl Shape {
    pub(super) fn of(camera: &plan::Camera, mode: u32) -> Shape {
        Shape {
            mode,
            render: camera.render,
            output: camera.output,
            hdr: camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted: camera.depth_inverted(),
            auto_exposure: camera.flags & plan::FFX_AUTO_EXPOSURE != 0,
            display_motion_vectors: camera.display_motion_vectors(),
        }
    }
}

/// What differs between the feature made by the warm start and the first real use, as the names of the parts; empty: the feature
/// serves it. (A smaller render than the warm one with the same mode is served: DLSS takes it as a sub-rectangle of the size it
/// was made for, `plan::pick_mode`.)
pub(super) fn differences(warm: &Shape, real: &Shape) -> Vec<&'static str> {
    let mut parts = Vec::new();
    if warm.mode != real.mode {
        parts.push("the DLSS mode");
    }
    if warm.output != real.output {
        parts.push("the output size");
    }
    if warm.hdr != real.hdr {
        parts.push("HDR");
    }
    if warm.depth_inverted != real.depth_inverted {
        parts.push("inverted depth");
    }
    if warm.auto_exposure != real.auto_exposure {
        parts.push("auto exposure");
    }
    if warm.display_motion_vectors != real.display_motion_vectors {
        parts.push("the motion vectors' size");
    }
    if warm.mode == real.mode && (real.render[0] > warm.render[0] || real.render[1] > warm.render[1]) {
        parts.push("a render size above the warm one");
    }
    parts
}

/// What the warm start made for Super Resolution.
static MADE: Mutex<Option<Shape>> = Mutex::new(None);

fn made() -> std::sync::MutexGuard<'static, Option<Shape>> {
    MADE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes frame generation's warm start was asked for (nothing else is kept).
static FG_FOR: Mutex<Option<[u32; 2]>> = Mutex::new(None);

/// The title made its upscaler: start what was asked ([`super::upscaler_created`]).
pub(super) fn created(flags: u32, max_render: [u32; 2], max_output: [u32; 2]) {
    let ask = ask();
    if !ask.any() {
        return;
    }
    if max_render.contains(&0) || max_output.contains(&0) || max_render[0] > max_output[0] || max_render[1] > max_output[1] {
        tracing::info!(?max_render, ?max_output, "VICTORY_DLSS_WARM: not started: the upscaler's sizes are not a render within an output");
        return;
    }
    if ask.sr && SR.claim(Stage::Running) {
        let spawned = std::thread::Builder::new()
            .name("victory-dlss-warm".into())
            .spawn(move || sr_job(flags, max_render, max_output));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "VICTORY_DLSS_WARM: the thread did not start; DLSS is made at its first use");
            SR.finish(false);
        }
    }
    if ask.fg && FG.claim(Stage::Pending) {
        *FG_FOR.lock().unwrap_or_else(|e| e.into_inner()) = Some(max_output);
    }
}

/// Whether frame generation's warm start is to be done at this present (a load of an atomic, on every present).
pub(super) fn fg_due() -> bool {
    FG.stage() == Stage::Pending
}

/// Frame generation's warm start, on the presenting thread, with `calls`' lock held by the caller: its options off with its
/// resources kept and the fields the switch-on gives, then its allocation; the amount `wanted` is what the switch-on will ask.
pub(super) fn fg_run(sl: &super::Sl, set_options: abi::SlDlssgSetOptions, back_buffer: [u32; 2], wanted: u32, is_on: bool) {
    if !FG.advance(Stage::Pending, Stage::Running) {
        return;
    }
    if is_on {
        // (Frame generation is on already: its resources are made, and its options are not ours to turn off.)
        FG.finish(false);
        return;
    }
    let _all = step!("DLSS warm: frame generation (options off, slAllocateResources)");
    let Some(host) = crate::host::host() else {
        FG.finish(false);
        return;
    };
    let size = FG_FOR.lock().unwrap_or_else(|e| e.into_inner()).take();
    if wanted == 0 {
        tracing::info!("VICTORY_DLSS_WARM: frame generation is asked off: nothing made early");
        FG.finish(false);
        return;
    }
    if size.is_some_and(|s| s != back_buffer) {
        // (The back buffer is what frame generation sizes its memory by; the upscaler's output is what it will show.)
        tracing::info!(upscaler_output = ?size, ?back_buffer, "VICTORY_DLSS_WARM: the back buffer is not the upscaler's output size: frame generation made for the back buffer's");
    }
    let Some(allocate) = sl.allocate_resources else {
        tracing::info!("VICTORY_DLSS_WARM: this Streamline has no slAllocateResources: frame generation is made at its first use");
        FG.finish(false);
        return;
    };
    let before = host.video_memory_os();
    host.log_video_memory("right before the frame generation warm start");
    let viewport = abi::ViewportHandle::new(super::VIEWPORT_FG);
    // (The fields the switch-on gives, `present_begins`; the mode is the only difference.)
    let mut options = abi::DlssgOptions::new(abi::DLSSG_OFF);
    options.num_frames_to_generate = wanted.max(2) - 1;
    options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
    options.num_back_buffers = crate::host::BUFFERS;
    options.color_width = back_buffer[0];
    options.color_height = back_buffer[1];
    options.on_error_callback = Some(super::present_error);
    let set = {
        let _step = step!("DLSS warm: slDLSSGSetOptions (off, resources kept)");
        // SAFETY: filled options for viewport 0, on the presenting thread.
        unsafe { set_options(&viewport, &options) }
    };
    if set != 0 {
        tracing::info!(code = set, result = abi::result_name(set), "VICTORY_DLSS_WARM: frame generation's options were not taken: made at its first use");
        FG.finish(false);
        return;
    }
    let code = {
        let _step = step!("DLSS warm: slAllocateResources (frame generation)");
        // SAFETY: our viewport; frame generation's options for it are set.
        unsafe { allocate(abi::FEATURE_DLSS_G, &viewport) }
    };
    let after = host.video_memory_os();
    let rose_mb = match (before, after) {
        (Some(b), Some(a)) => Some((a[1] as i64 - b[1] as i64) >> 20),
        _ => None,
    };
    host.log_video_memory("right after the frame generation warm start");
    tracing::info!(
        code,
        result = abi::result_name(code),
        card_use_rose_mb = ?rose_mb,
        "VICTORY_DLSS_WARM: slAllocateResources of frame generation (off, resources kept until the first upscaling switches it on)"
    );
    // (Held when the library took it and the card's use says it did: the budget then stops keeping room for it.)
    if code == 0 && rose_mb.is_some_and(|mb| mb >= 64) {
        super::budget::fg_held(true);
    }
    FG.finish(code == 0);
}

/// The helper thread's job: DLSS made for the title's sizes before the title asks.
fn sr_job(flags: u32, render: [u32; 2], output: [u32; 2]) {
    let _all = step!("DLSS warm: Super Resolution (the whole job)");
    let began = std::time::Instant::now();
    // The device hand-over and the host come with the title's graphics start; wait for them, with a bound.
    let host = loop {
        if super::DLSS_GIVEN_UP.load(Relaxed) || super::EVALUATED_ALL.load(Relaxed) > 0 {
            tracing::info!("VICTORY_DLSS_WARM: not needed: the title has upscaled already");
            SR.finish(false);
            return;
        }
        if super::DLSS_READY.load(Acquire)
            && super::FUNCTIONS.get().is_some()
            && let Some(host) = crate::host::host()
        {
            break host;
        }
        if began.elapsed() > std::time::Duration::from_secs(60) {
            tracing::info!("VICTORY_DLSS_WARM: not started: DLSS or the host device was not ready within 60 s");
            SR.finish(false);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let made_ok = make_sr(host, flags, render, output);
    SR.finish(made_ok);
}

fn make_sr(host: &crate::host::Host, flags: u32, render: [u32; 2], output: [u32; 2]) -> bool {
    use super::{COLOUR, DEPTH, EXPOSURE, MOTION, OUTPUT, SHADER_READ, Textures, UNORDERED, texture};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let device = &host.device;
    let before = host.video_memory_os();
    host.log_video_memory("right before the DLSS warm start");
    // The title's first dispatch of 2026-12-01 (log): jitter 0, motion vector scale 1, the far plane named first.
    let camera = plan::Camera {
        jitter: [0.0, 0.0],
        motion_scale: [1.0, 1.0],
        render,
        output,
        near: 10_000.0,
        far: 0.15,
        fov_y: 0.5829,
        reset: true,
        flags,
    };
    let stand_ins = {
        let _step = step!("DLSS warm: stand-in textures");
        (|| -> windows::core::Result<_> {
            let colour = texture(device, render, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
            let depth = texture(device, render, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, SHADER_READ)?;
            let motion = texture(device, camera.motion_size(), DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
            let out = texture(device, output, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, UNORDERED)?;
            let exposure = if flags & plan::FFX_AUTO_EXPOSURE == 0 {
                Some(texture(device, [1, 1], DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?)
            } else {
                None
            };
            Ok((colour, depth, motion, out, exposure))
        })()
    };
    let (colour, depth, motion, out, exposure) = match stand_ins {
        Ok(made) => made,
        Err(e) => {
            tracing::info!(error = %e, "VICTORY_DLSS_WARM: the stand-in textures were not made: DLSS is made at its first use");
            return false;
        }
    };
    let mut textures: Textures = Default::default();
    textures[COLOUR] = Some((colour, SHADER_READ));
    textures[DEPTH] = Some((depth, SHADER_READ));
    textures[MOTION] = Some((motion, SHADER_READ));
    textures[EXPOSURE] = exposure.map(|e| (e, SHADER_READ));
    textures[OUTPUT] = Some((out, UNORDERED));
    let list = match host.new_list() {
        Ok(list) => list,
        Err(e) => {
            tracing::info!(error = %e, "VICTORY_DLSS_WARM: no command list: DLSS is made at its first use");
            return false;
        }
    };
    let id = super::NEXT_ID.fetch_add(1, Relaxed) + 1;
    let recorded = {
        let _step = step!("DLSS warm: record (optimal sizes, options, constants, tags, slEvaluateFeature)");
        super::record(list.list.as_raw(), &textures, &camera, 1.0, id)
    };
    list.close();
    let recorded = match recorded {
        Ok(recorded) => recorded,
        Err(why) => {
            tracing::info!(error = %why, "VICTORY_DLSS_WARM: DLSS did not record on the stand-ins: it is made at its first use");
            // (The list is closed and never run: nothing of Streamline's waits for it.)
            return false;
        }
    };
    {
        let _step = step!("DLSS warm: run on the card and wait (the driver's first run of DLSS)");
        host.execute_sync_internal(&list);
    }
    // SAFETY: a plain query.
    if let Err(e) = unsafe { device.GetDeviceRemovedReason() } {
        tracing::warn!(error = %e, "VICTORY_DLSS_WARM: the device was removed after the DLSS warm start");
        return false;
    }
    drop(list);
    drop(textures);
    let shape = Shape::of(&camera, recorded.mode);
    *made() = Some(shape);
    super::budget::sr_held();
    let after = host.video_memory_os();
    host.log_video_memory("right after the DLSS warm start");
    tracing::info!(
        ?shape,
        optimal = ?recorded.optimal,
        card_use_rose_mb = ?match (before, after) {
            (Some(b), Some(a)) => Some((a[1] as i64 - b[1] as i64) >> 20),
            _ => None,
        },
        "VICTORY_DLSS_WARM: DLSS Super Resolution is made for the title's sizes, before its first upscaling"
    );
    true
}

/// The first real upscaling of the run asks for `real`: whether the feature the warm start made serves it, said once.
pub(super) fn first_real(real: &Shape) {
    if !ask().any() {
        return;
    }
    let stage = SR.stage();
    let warm = *made();
    match (stage, warm) {
        (Stage::Done, Some(warm)) => {
            let parts = differences(&warm, real);
            if parts.is_empty() {
                tracing::info!(?real, "VICTORY_DLSS_WARM: the first upscaling found DLSS made: the feature made at the start serves it");
            } else {
                tracing::warn!(?warm, ?real, differs = ?parts, "VICTORY_DLSS_WARM: the first upscaling differs from the warm start: DLSS makes its feature again (as without the switch)");
            }
        }
        (stage, _) => {
            tracing::info!(?stage, "VICTORY_DLSS_WARM: the first upscaling found no DLSS made early: it makes it (as without the switch)");
        }
    }
    if ask().fg {
        tracing::info!(stage = ?FG.stage(), "VICTORY_DLSS_WARM: frame generation's warm start at the first upscaling");
    }
}

/// The title's upscaler was destroyed: DLSS's resources were freed, the warm feature's with them.
pub(super) fn lost() {
    if SR.advance(Stage::Done, Stage::Lost) {
        *made() = None;
        tracing::info!("VICTORY_DLSS_WARM: the title's upscaler was destroyed after the warm start: DLSS's feature is made again at the next upscaling");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> Shape {
        Shape {
            mode: abi::DLSS_MAX_QUALITY,
            render: [1280, 720],
            output: [1920, 1080],
            hdr: true,
            depth_inverted: true,
            auto_exposure: true,
            display_motion_vectors: false,
        }
    }

    #[test]
    fn the_switch_is_off_unless_it_names_what_it_asks() {
        assert_eq!(Ask::parse(None), Ask::default());
        assert_eq!(Ask::parse(Some("0")), Ask::default());
        assert_eq!(Ask::parse(Some("")), Ask::default());
        assert_eq!(Ask::parse(Some("maybe")), Ask::default());
        for both in ["1", "on", " ON ", "both", "all"] {
            assert_eq!(Ask::parse(Some(both)), Ask { sr: true, fg: true }, "{both}");
        }
        assert_eq!(Ask::parse(Some("sr")), Ask { sr: true, fg: false });
        assert_eq!(Ask::parse(Some("FG")), Ask { sr: false, fg: true });
    }

    #[test]
    fn a_step_is_claimed_once_and_ends_made_or_not() {
        let m = Machine::new();
        assert_eq!(m.stage(), Stage::Idle);
        assert!(m.claim(Stage::Running));
        assert!(!m.claim(Stage::Running), "a second context does not start a second job");
        assert!(!m.claim(Stage::Pending));
        m.finish(true);
        assert_eq!(m.stage(), Stage::Done);
        m.finish(false);
        assert_eq!(m.stage(), Stage::Done, "only a running step ends");
        assert!(m.advance(Stage::Done, Stage::Lost));
        assert!(!m.advance(Stage::Done, Stage::Lost));
        assert_eq!(m.stage(), Stage::Lost);
    }

    #[test]
    fn frame_generation_waits_for_a_present_and_runs_once() {
        let m = Machine::new();
        assert!(m.claim(Stage::Pending));
        assert_eq!(m.stage(), Stage::Pending);
        assert!(m.advance(Stage::Pending, Stage::Running), "the first present takes it");
        assert!(!m.advance(Stage::Pending, Stage::Running), "the second does not");
        m.finish(false);
        assert_eq!(m.stage(), Stage::Failed);
    }

    #[test]
    fn the_same_sizes_and_flags_are_served_by_the_feature_made_before() {
        assert!(differences(&shape(), &shape()).is_empty());
        // The same mode with a smaller render is served (a sub-rectangle of the size the feature was made for).
        let smaller = Shape { render: [1024, 576], ..shape() };
        assert!(differences(&shape(), &smaller).is_empty());
    }

    #[test]
    fn a_different_size_or_flag_makes_the_feature_again_and_names_why() {
        let real = Shape { output: [2560, 1440], ..shape() };
        assert_eq!(differences(&shape(), &real), ["the output size"]);
        let real = Shape { mode: abi::DLSS_BALANCED, hdr: false, ..shape() };
        assert_eq!(differences(&shape(), &real), ["the DLSS mode", "HDR"]);
        let real = Shape { depth_inverted: false, auto_exposure: false, display_motion_vectors: true, ..shape() };
        assert_eq!(differences(&shape(), &real), ["inverted depth", "auto exposure", "the motion vectors' size"]);
        let larger = Shape { render: [1920, 1080], ..shape() };
        assert_eq!(differences(&shape(), &larger), ["a render size above the warm one"]);
    }

    #[test]
    fn the_shape_reads_the_flags_the_title_made_its_upscaler_with() {
        // 0x29 of the first context of 2026-12-01: HDR, inverted depth, auto exposure.
        let camera = plan::Camera {
            jitter: [0.0; 2],
            motion_scale: [1.0; 2],
            render: [1280, 720],
            output: [1920, 1080],
            near: 10_000.0,
            far: 0.15,
            fov_y: 0.58,
            reset: true,
            flags: 0x29,
        };
        assert_eq!(Shape::of(&camera, abi::DLSS_MAX_QUALITY), shape());
    }
}

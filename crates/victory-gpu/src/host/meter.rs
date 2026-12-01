//! The frame meter: the frame rate in the window's caption every second, and the lines of statistics (every second and
//! every five) in the log.
//!
//! The lines are the work of ~14 ms a second (a few dozen lines read the counters of every part of the layer and format
//! them; every fifth second ~25 ms), and they are made by the thread that presents, the lane: time on the lane's critical
//! path (`VICTORY_CRIT`, CRIT-D1: from the swap chain's return to the end of the present job 13.6 ms at the 95th
//! percentile, 25 ms at the 99th, in 9 % of the frames, 1.4 ms a frame on average). Unless `VICTORY_METER_ASIDE=0` the
//! lane only counts and hands the second to a thread of its own, which says the same lines (what they read are atomics
//! and sums by thread that no thread owns).

use super::*;
use super::caption;

/// One second of frames, as the lane counted it: what the lines of the second are said of.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Second {
    /// Frames presented in it.
    pub frames: f64,
    /// Seconds it took (a little over 1; more where seconds were joined because the one before was still being said).
    pub secs: f64,
    /// Draws made in it, all frames together.
    pub draws: f64,
}

impl Second {
    /// This second with `other`, which came after it, as one (the rates are what one long second's would be).
    pub(super) fn then(self, other: Second) -> Second {
        Second {
            frames: self.frames + other.frames,
            secs: self.secs + other.secs,
            draws: self.draws + other.draws,
        }
    }

    /// Frames a second.
    pub(super) fn fps(&self) -> f64 {
        self.frames / self.secs
    }

    /// Milliseconds a frame.
    pub(super) fn ms(&self) -> f64 {
        self.secs * 1000.0 / self.frames
    }

    /// Draws a frame.
    pub(super) fn draws_per_frame(&self) -> f64 {
        self.draws / self.frames
    }
}

/// A second handed to the thread of the lines and not taken yet, and the wake for it.
struct Mailbox {
    seconds: Mutex<Option<Second>>,
    ready: std::sync::Condvar,
}

impl Mailbox {
    /// Hands a second over; one that was not taken yet is joined with it, so that what the lines divide by is what they
    /// read (the counters go back to 0 when they are read).
    fn give(&self, second: Second) {
        let mut waiting = self.seconds.lock().unwrap_or_else(|e| e.into_inner());
        *waiting = Some(match waiting.take() {
            Some(before) => before.then(second),
            None => second,
        });
        drop(waiting);
        self.ready.notify_one();
    }

    /// What was handed over, if anything was.
    #[cfg(test)]
    fn take(&self) -> Option<Second> {
        self.seconds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Waits for a second to be handed over and takes it.
    fn wait(&self) -> Second {
        let mut waiting = self.seconds.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(second) = waiting.take() {
                return second;
            }
            waiting = self.ready.wait(waiting).unwrap_or_else(|e| e.into_inner());
        }
    }
}

static MAILBOX: Mailbox = Mailbox {
    seconds: Mutex::new(None),
    ready: std::sync::Condvar::new(),
};

/// Whether the lines are said by a thread of ours and not by the lane (on unless `VICTORY_METER_ASIDE=0`: CRIT2-M1 measured it, display -2.31 +-0.86 ms/frame, 95th percentile -12 ms).
fn aside() -> bool {
    crate::ab::live_value!("VICTORY_METER_ASIDE", bool, crate::ab::unless_zero)
}

/// What the lines keep from one second to the next.
struct Lines {
    /// When the five-second lines were last said.
    logged: std::time::Instant,
    /// The time of each frame, for the line of frame times (the lane adds a frame at a time).
    times: std::sync::Arc<Mutex<frame_times::Times>>,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
pub(super) struct Meter {
    since: std::time::Instant,
    frames: u32,
    drawn: u64,
    times: std::sync::Arc<Mutex<frame_times::Times>>,
    /// The lines: said by the lane, or by the thread of the lines (which shares it) with the switch on.
    lines: std::sync::Arc<Mutex<Lines>>,
    /// The window the caption goes to, and what was seen of its text.
    window: caption::Watch,
}

impl Meter {
    pub(super) fn new() -> Self {
        let now = std::time::Instant::now();
        let times = std::sync::Arc::new(Mutex::new(frame_times::Times::new()));
        Meter {
            since: now,
            frames: 0,
            drawn: crate::draw::drawn(),
            times: times.clone(),
            lines: std::sync::Arc::new(Mutex::new(Lines {
                logged: now,
                times,
                #[cfg(feature = "diagnostics")]
                copy_stats_frames: 0,
            })),
            window: caption::Watch::default(),
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    #[cfg(feature = "diagnostics")]
    pub(super) fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    pub(super) fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.times.lock().unwrap_or_else(|e| e.into_inner()).frame();
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let second = Second {
            frames: f64::from(self.frames),
            secs: elapsed.as_secs_f64(),
            draws: (drawn - self.drawn) as f64,
        };
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        let (fps, ms, draws) = (second.fps(), second.ms(), second.draws_per_frame());
        if aside() {
            self.give(second);
        } else {
            self.lines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .say(&second);
        }
        // The window the text goes to (the swap chain's, or the process's own now if that one is gone) and the text it has
        // now, read without a message: the game's own caption is what comes before our statistics, read again every
        // second (a title that names its window late, or changes the name, is followed).
        let hwnd = self.window.window(hwnd, title_window);
        let mut buffer = [0u16; 512];
        // SAFETY: a window handle and a buffer of that length.
        let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
        let current = &buffer[..(n.max(0) as usize).min(buffer.len())];
        self.window.read(current);
        // With frame generation showing more frames than are rendered, both rates.
        let text = match crate::streamline::shown_per_frame() {
            1 => format!(
                "{}{fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame",
                caption::MARK
            ),
            per => format!(
                "{}{fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame",
                caption::MARK,
                fps * f64::from(per)
            ),
        };
        // While the game's shaders are being compiled (a first start, a new driver): how far it is.
        let text = match crate::pipeline::compile_progress() {
            Some(progress) => format!("{text} | COMPILING {progress}"),
            None => text,
        };
        let text = caption::compose(caption::base(current), &text);
        // Setting the text waits for the window's thread (a title thread, which may not pump for a while), so a thread of
        // ours does it with a time limit and presenting never waits: it leaves the newest text, and the thread takes it
        // when free.
        static SLOT: caption::Slot = caption::Slot::new();
        caption::start(&SLOT);
        SLOT.put(hwnd.0 as usize, text);
    }

    /// Hands the second to the thread of the lines (made at the first).
    fn give(&self, second: Second) {
        static THREAD: std::sync::Once = std::sync::Once::new();
        THREAD.call_once(|| {
            let lines = self.lines.clone();
            let _ = std::thread::Builder::new()
                .name("victory-meter".into())
                .spawn(move || {
                    loop {
                        let second = MAILBOX.wait();
                        lines.lock().unwrap_or_else(|e| e.into_inner()).say(&second);
                    }
                });
        });
        MAILBOX.give(second);
    }
}

impl Lines {
    /// Says the lines of `second`.
    fn say(&mut self, second: &Second) {
        // The counts of the per-event lines of this second (`eventlog`): `n` of the line is the events since the last one.
        crate::eventlog::flush();
        let (frames, ms, fps, draws) = (
            second.frames,
            second.ms(),
            second.fps(),
            second.draws_per_frame(),
        );
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += frames as u64;
        }
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] =
            [0, 1].map(|i| SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] =
            [0, 1].map(|i| COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames);
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            target: "victory_gpu::host",
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
        );
        let [empty, all] = crate::host::EMPTY_NOTES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        if all > 0.0 {
            tracing::info!(
                target: "victory_gpu::host",
                "batched indirect executions per frame: {all:.0}, of them {empty:.0} ({:.0} %) ask for no work once clamped (VICTORY_INDIRECT_PREDICATE={} skips those on the card)",
                100.0 * empty / all,
                u8::from(crate::draw::predicate_on()),
            );
        }
        crate::shadow::exact_line(frames);
        crate::geom::line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::parks::line(frames);
        crate::queue::behind_line(frames);
        crate::streamline::line(frames);
        card_clock_line(frames, ms);
        spans::line(frames);
        bus::line(frames);
        crate::heat::line(frames);
        crate::shadow::place_line();
        crate::echo::line(frames);
        crate::shadow::back_line(frames);
        crate::pagedrive::line(frames);
        crate::dirtylane::line(frames);
        crate::shadow::skipcheck::line(frames);
        crate::refresh1::line(frames);
        crate::rpool1::line(frames);
        super::pieces::line(frames);
        crate::refresh3::line(frames);
        crate::refresh4::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        #[cfg(feature = "diagnostics")]
        {
            let [reset, record, close, execute, lists] =
                [0, 1, 2, 3, 4].map(|i| SYNC_LIST[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if lists > 0.0 {
                tracing::info!(
                    target: "victory_gpu::host",
                    "the list that brings copies in the card's memory up to date, per frame: {lists:.1} lists, {:.2} ms resetting allocator and list,                      {:.2} recording, {:.2} closing, {:.2} giving it to the queue ({:.0} us a list in all)",
                    reset / 1e6,
                    record / 1e6,
                    close / 1e6,
                    execute / 1e6,
                    (reset + record + close + execute) / 1e3 / lists
                );
            }
        }
        {
            let [passes, pieces, compares] =
                [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let gpu_ro_left =
                crate::shadow::GPU_RO_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + gpu_ro_left > 0.0 {
                tracing::info!(
                    target: "victory_gpu::host",
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \n                     {gpu_ro_left:.1} MB declared written in GPU-read-only memory clipped (VICTORY_GPU_RO_SKIP)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] = [0, 1, 2, 3].map(|i| {
                crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
            });
            if all >= 1.0 {
                tracing::info!(
                    target: "victory_gpu::host",
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            {
                use crate::texture::ranges;
                let [read, hash, detile] = [0, 1, 2].map(|i| ranges::TIME[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
                let [n, bytes, span, skipped] =
                    [0, 1, 2, 3].map(|i| ranges::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
                let [copies, copies_left, left_bytes] =
                    [0, 1, 2].map(|i| crate::texture::UPLOAD_COPIES[i].load(Ordering::Relaxed));
                if read + hash + detile + n >= 1.0 {
                    tracing::info!(
                        target: "victory_gpu::host",
                        "texture refreshes per frame, all threads, of what is done to title memory: {read:.1} ms reading it through the                          kernel, {hash:.1} ms hashing it, {detile:.1} ms detiling it into staging buffers; by the levels the title holds                          (VICTORY_UPLOAD_RANGES, now {}): {n:.0} refreshes read {:.1} MB where the whole spans are {:.1} MB, {:.1} MB of                          staging buffers not zero-filled; upload copy commands since the start: {copies} recorded, {copies_left} left out                          ({} MB)",
                        if ranges::on() { "on" } else { "off" },
                        bytes / 1e6,
                        span / 1e6,
                        skipped / 1e6,
                        left_bytes >> 20
                    );
                }
            }
            // TEXUP2: what made the uploads of the texture pass (every build), and what the levels look found.
            {
                use crate::texture::levels;
                let cause: Vec<(u64, u64)> = levels::CAUSE
                    .iter()
                    .map(|c| (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed) >> 20))
                    .collect();
                let [asked, same, some, all, left, left_bytes, lacking, _, noted, dropped] =
                    std::array::from_fn(|i| levels::STATS[i].load(Ordering::Relaxed));
                let [passes, arrived, seen] = std::array::from_fn(|i| crate::texprio::STATS[i].load(Ordering::Relaxed));
                if cause.iter().any(|c| c.0 > 0) {
                    tracing::info!(
                        target: "victory_gpu::host",
                        "texture pass uploads since the start by what made them (uploads, MB): {}; VICTORY_UPLOAD_LEVELS (now {}): {asked} looks at what \
                         the host copy holds, {same} found nothing changed (no upload), {some} found some held levels changed (those alone are \
                         written), {all} found all of them changed or none noted; {left} held levels and {} MB of title memory left out of \
                         uploads, {lacking} looks with a held level without tiles (written whatever its bytes); levels noted as held by the card \
                         {noted}, dropped {dropped}; VICTORY_TEX_ONSCREEN (now {}): {passes} passes ordered, {arrived} slots first for a level that \
                         arrived, {seen} for being seen sampled",
                        cause
                            .iter()
                            .zip(levels::CAUSES)
                            .map(|(c, name)| format!("{name} {} ({} MB)", c.0, c.1))
                            .collect::<Vec<_>>()
                            .join(", "),
                        if levels::on() { "on" } else { "off" },
                        left_bytes >> 20,
                        if crate::texprio::on() { "on" } else { "off" },
                    );
                }
            }
            // ROOM2: the room taken from the textures off screen for the ones on screen (`VICTORY_ROOM_PRIO=1`).
            if crate::roomprio::on() {
                use crate::roomprio as rp;
                let s: Vec<u64> = rp::STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
                let [on_n, denied_n, denied_levels, on_bytes, off_n, off_bytes] = crate::tiles::onscreen_census();
                tracing::info!(
                    target: "victory_gpu::host",
                    "room priority (VICTORY_ROOM_PRIO, on screen = noted within {} s, reclaim after {} s silent, ceiling {} % of the budget, \
                     at most {} MB held): tiles reclaimed {} ({} levels of {} textures), tiles granted by priority {} ({} levels, {} MB held \
                     now), {} levels asked for and refused (ceiling, ledger or no heap); levels still denied to textures on screen {} \
                     ({denied_n} of the {on_n} textures on screen, which hold {} MB); {off_n} textures off screen hold {} MB in large \
                     levels; textures the lod feedback named {}; waiting textures on screen asked again {}",
                    rp::onscreen_ms() / 1000,
                    rp::idle_ms() / 1000,
                    rp::ceiling_percent(),
                    rp::max_bytes() >> 20,
                    s[rp::RECLAIMED_TILES],
                    s[rp::RECLAIMED_LEVELS],
                    s[rp::RECLAIMED_TEXTURES],
                    s[rp::GRANTED_TILES],
                    s[rp::GRANTED_LEVELS],
                    rp::HELD.held() >> 20,
                    s[rp::REFUSED],
                    denied_levels,
                    on_bytes >> 20,
                    off_bytes >> 20,
                    s[rp::SEEN],
                    s[rp::ASKED_AGAIN],
                );
            }
            // New memory waited for ([`resident`], [`mapped`]): their totals since the start are said every
            // 1,000 and 200 calls, which tells nothing of one stretch of the run; the stall of a scene's first
            // seconds is where they cost 3 to 5 ms a call against 0.3 before it (V3d, card at its budget).
            {
                static SAID: [std::sync::atomic::AtomicU64; 4] =
                    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
                let now = [
                    RESIDENT[0].load(Ordering::Relaxed),
                    RESIDENT[1].load(Ordering::Relaxed),
                    MAPPED[0].load(Ordering::Relaxed),
                    MAPPED[1].load(Ordering::Relaxed),
                ];
                let [made, made_us, mapped_n, mapped_us] = std::array::from_fn(|i| {
                    now[i].saturating_sub(SAID[i].swap(now[i], Ordering::Relaxed))
                });
                if made + mapped_n > 0 {
                    let [made_batches, mapped_batches] = [&RESIDENT_BATCHES, &MAPPED_BATCHES]
                        .map(|b| b.swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        target: "victory_gpu::host",
                        "new card memory waited for per frame, all threads (VICTORY_WAIT_RESIDENT=0: not; VICTORY_RESIDENT_BATCH=0: no batches,                          now {}): {:.1} MakeResident calls in {made_batches:.1} batches {:.1} ms, {:.1} waits for the mapping in {mapped_batches:.1} round trips {:.1} ms",
                        if batch_residency() { "on" } else { "off" },
                        made as f64 / frames,
                        made_us as f64 / 1000.0 / frames,
                        mapped_n as f64 / frames,
                        mapped_us as f64 / 1000.0 / frames
                    );
                }
            }
            let [through, left, filled, short] = [0, 1, 2, 3]
                .map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    target: "victory_gpu::host",
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
        }
        {
            let [copies, joined] =
                [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    target: "victory_gpu::host",
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            self.times.lock().unwrap_or_else(|e| e.into_inner()).line();
            crate::threadcpu::line();
            tracing::info!(
                target: "victory_gpu::host",
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            crate::vram::log();
            crate::rawread::line();
            {
                let [queued, due, away, partly, oldest] = [0, 1, 2, 3, 4]
                    .map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    target: "victory_gpu::host",
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            {
                let [same, changed] = [0, 1].map(|i| crate::draw::HEAP_TEXTURES_RECHECKED[i].load(Ordering::Relaxed));
                tracing::info!(
                    target: "victory_gpu::host",
                    "{same} looks at uploaded textures picked by index found their memory as it was, {changed} found it changed; {}",
                    crate::draw::changed::line()
                );
                if crate::texwatch::level() != 0 || crate::texwatch::ever() {
                    tracing::info!(target: "victory_gpu::host", "{}", crate::texwatch::line());
                }
                if crate::bakewake::used() {
                    tracing::info!(target: "victory_gpu::host", "{}", crate::bakewake::line());
                }
                if crate::mosaic::level() != 0 || crate::tilerest::rest_ms() != 0 {
                    tracing::info!(target: "victory_gpu::host", "{}", crate::mosaic::line());
                }
                if crate::mosaic4::used() {
                    tracing::info!(target: "victory_gpu::host", "{}", crate::mosaic4::line());
                }
                if crate::bakeclean::used() {
                    tracing::info!(target: "victory_gpu::host", "{}", crate::bakeclean::line());
                }
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] =
                    [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] =
                    [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    target: "victory_gpu::host",
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] =
                    [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] = [0, 1, 2, 3]
                    .map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    target: "victory_gpu::host",
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            if crate::provenance::on() {
                tracing::info!(target: "victory_gpu::host", "{}", crate::provenance::line());
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                target: "victory_gpu::host",
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    target: "victory_gpu::host",
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            tracing::info!(
                target: "victory_gpu::host",
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3]
                    .map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    target: "victory_gpu::host",
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                lines_aside(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        target: "victory_gpu::host",
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_has_its_rates_and_two_joined_are_the_rates_of_one_long_second() {
        let one = Second {
            frames: 10.0,
            secs: 1.05,
            draws: 5000.0,
        };
        assert!((one.fps() - 10.0 / 1.05).abs() < 1e-9);
        assert!((one.ms() - 105.0).abs() < 1e-9);
        assert!((one.draws_per_frame() - 500.0).abs() < 1e-9);
        let two = one.then(Second {
            frames: 11.0,
            secs: 1.0,
            draws: 5600.0,
        });
        assert_eq!(
            two,
            Second {
                frames: 21.0,
                secs: 2.05,
                draws: 10600.0
            }
        );
        // (Frames and draws add up: the per-frame numbers are those of all the frames of both.)
        assert!((two.draws_per_frame() - 10600.0 / 21.0).abs() < 1e-9);
    }

    #[test]
    fn seconds_handed_over_before_the_thread_took_them_are_joined_and_taken_once() {
        let box_ = Mailbox {
            seconds: Mutex::new(None),
            ready: std::sync::Condvar::new(),
        };
        assert_eq!(box_.take(), None);
        box_.give(Second {
            frames: 10.0,
            secs: 1.0,
            draws: 100.0,
        });
        box_.give(Second {
            frames: 9.0,
            secs: 1.0,
            draws: 90.0,
        });
        assert_eq!(
            box_.take(),
            Some(Second {
                frames: 19.0,
                secs: 2.0,
                draws: 190.0
            })
        );
        assert_eq!(box_.take(), None, "taken once");
        box_.give(Second {
            frames: 5.0,
            secs: 1.0,
            draws: 50.0,
        });
        assert_eq!(
            box_.wait(),
            Second {
                frames: 5.0,
                secs: 1.0,
                draws: 50.0
            }
        );
    }

    #[test]
    fn a_waiting_thread_wakes_when_a_second_is_handed_over() {
        let box_ = std::sync::Arc::new(Mailbox {
            seconds: Mutex::new(None),
            ready: std::sync::Condvar::new(),
        });
        let waiting = {
            let box_ = box_.clone();
            std::thread::spawn(move || box_.wait())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        box_.give(Second {
            frames: 3.0,
            secs: 1.0,
            draws: 30.0,
        });
        assert_eq!(
            waiting.join().unwrap(),
            Second {
                frames: 3.0,
                secs: 1.0,
                draws: 30.0
            }
        );
    }

    #[test]
    fn the_switch_is_on_unless_zero() {
        // (Read once; the test environment does not set it.)
        if std::env::var_os("VICTORY_METER_ASIDE").is_none() {
            assert!(aside());
        }
    }
}

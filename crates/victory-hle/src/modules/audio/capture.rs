//! Debugging aid: `VICTORY_AUDIO_CAPTURE=<file.wav>` records what the title
//! plays, 48 kHz stereo 16-bit, through process loopback: our own process
//! tree only, never the rest of the host's mix. Stretches where nothing was
//! played are written as silence, so the file keeps real time, from the
//! moment the recorder started (about the title's start): the second `t` of
//! the file is the second `t` of the title's log.
//!
//! The recording is bounded: `VICTORY_AUDIO_CAPTURE_MAX_S` seconds (default
//! 1200, 230 MB); after that the file stays as it is and the recorder only
//! keeps counting. Beside the wav, `<file>.txt` holds what the recorder
//! counted (packets, discontinuities the system flagged, stretches where
//! nothing was played, the peak, samples at full scale), kept up to date each
//! second and logged every 10 s, so that a recording says how clean it is
//! before anyone listens. A file on the system drive is refused.
//!
//! The recorder runs in a child copy of this executable: an audio client
//! in the title's process raises that process's timer resolution, which
//! changes how the title's own waits behave.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_LOOPBACK,
    AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
    AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
    ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVE_FORMAT_PCM, WAVEFORMATEX,
};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
use windows::Win32::Foundation::WAIT_OBJECT_0;
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_SYNCHRONIZE, Sleep, WaitForSingleObject,
};
use windows::core::{HRESULT, IUnknown, Interface, Ref, implement};

use super::wav::{self, FRAME_BYTES, RATE, Tally};

/// Activation completes asynchronously; the recording thread polls for it.
#[implement(IActivateAudioInterfaceCompletionHandler)]
struct Activated;

impl IActivateAudioInterfaceCompletionHandler_Impl for Activated_Impl {
    fn ActivateCompleted(
        &self,
        _: Ref<IActivateAudioInterfaceAsyncOperation>,
    ) -> windows::core::Result<()> {
        Ok(())
    }
}

/// Names the process to record, in the recorder's environment.
const TARGET: &str = "VICTORY_AUDIO_CAPTURE_OF";

/// Starts the recorder if `VICTORY_AUDIO_CAPTURE` names a file. With this
/// module's debug log, also logs once a second what a `Sleep(1)` takes in
/// this process (the title's millisecond waits get the same).
pub fn start() {
    if tracing::enabled!(tracing::Level::DEBUG) {
        let _ = std::thread::Builder::new()
            .name("victory timing probe".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let at = Instant::now();
                    // SAFETY: plain wait.
                    unsafe { Sleep(1) };
                    let ms = at.elapsed().as_secs_f32() * 1000.0;
                    tracing::debug!(ms, "Sleep(1) took");
                }
            });
    }
    if let Some(path) = std::env::var_os("VICTORY_AUDIO_CAPTURE")
        && wav::on_system_drive(
            &path.to_string_lossy(),
            &std::env::var("SystemDrive").unwrap_or_default(),
        )
    {
        tracing::warn!(
            path = %Path::new(&path).display(),
            "audio capture not started: nothing of the work goes on the system drive"
        );
        return;
    }
    if victory_gpu::env_on("VICTORY_AUDIO_CAPTURE")
        && let Err(e) = std::env::current_exe().and_then(|exe| {
            std::process::Command::new(exe)
                .env(TARGET, std::process::id().to_string())
                .spawn()
        })
    {
        tracing::warn!("audio capture not started: {e}");
    }
}

/// In the recorder (a child started by [`start`]): records until the
/// target exits and returns true; false in any other process.
pub fn child() -> bool {
    let (Some(pid), Some(path)) = (
        std::env::var(TARGET).ok().and_then(|p| p.parse().ok()),
        std::env::var_os("VICTORY_AUDIO_CAPTURE"),
    ) else {
        return false;
    };
    if let Err(e) = record(pid, Path::new(&path)) {
        tracing::warn!("audio capture stopped: {e}");
    }
    true
}

fn record(pid: u32, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: COM calls with parameters built here; buffers are used only
    // between `GetBuffer` and `ReleaseBuffer`.
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
        let target = OpenProcess(PROCESS_SYNCHRONIZE, false, pid)?;
        let params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                },
            },
        };
        /// A `PROPVARIANT` holding a blob (`VT_BLOB`).
        #[repr(C)]
        struct Blob {
            vt: u16,
            reserved: [u16; 3],
            size: u32,
            data: *const AUDIOCLIENT_ACTIVATION_PARAMS,
        }
        let blob = Blob {
            vt: 0x41,
            reserved: [0; 3],
            size: size_of_val(&params) as u32,
            data: &params,
        };
        let handler: IActivateAudioInterfaceCompletionHandler = Activated.into();
        let operation = ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            &IAudioClient::IID,
            Some((&raw const blob).cast()),
            &handler,
        )?;
        let client = loop {
            let (mut hr, mut client) = (HRESULT(0), None::<IUnknown>);
            // Fails (`E_ILLEGAL_METHOD_CALL`) until activation completes.
            if operation.GetActivateResult(&mut hr, &mut client).is_ok() {
                hr.ok()?;
                break client.ok_or("no audio client")?.cast::<IAudioClient>()?;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let format = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: 2,
            nSamplesPerSec: RATE,
            nAvgBytesPerSec: RATE * FRAME_BYTES as u32,
            nBlockAlign: FRAME_BYTES as u16,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
            10_000_000,
            0,
            &format,
            None,
        )?;
        let capture: IAudioCaptureClient = client.GetService()?;
        let mut file = File::create(path)?;
        file.write_all(&wav::header(0))?;
        client.Start()?;
        // Time zero of the file is this moment (about the title's start, and
        // the time stamp of the log line below), not the first sound.
        let started = Instant::now();
        tracing::info!(path = %path.display(), "recording the title's audio");

        let max = wav::max_frames(std::env::var("VICTORY_AUDIO_CAPTURE_MAX_S").ok().as_deref());
        let sidecar = {
            let mut name = path.as_os_str().to_owned();
            name.push(".txt");
            std::path::PathBuf::from(name)
        };
        let (mut written, mut first) = (0u64, None);
        let mut tally = Tally::default();
        let (mut patched, mut said) = (Instant::now(), Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(10));
            let ended = WaitForSingleObject(target, 0) == WAIT_OBJECT_0;
            while capture.GetNextPacketSize()? > 0 {
                let (mut data, mut frames, mut flags, mut qpc) = (std::ptr::null_mut(), 0, 0, 0);
                capture.GetBuffer(&mut data, &mut frames, &mut flags, None, Some(&mut qpc))?;
                // Where this packet belongs, from its time stamp (100 ns).
                let start = *first.get_or_insert_with(|| {
                    // The packet is at most a poll and its own length old.
                    let age = started.elapsed().saturating_sub(Duration::from_millis(
                        u64::from(frames) * 1000 / u64::from(RATE) + 10,
                    ));
                    qpc.saturating_sub(age.as_micros() as u64 * 10)
                });
                let at = qpc.saturating_sub(start) * u64::from(RATE) / 10_000_000;
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0;
                let discontinuity = flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0;
                if written >= max {
                    // Full: the file stays as it is; the packets are counted.
                    tally.skipped(u64::from(frames), discontinuity);
                } else {
                    if at > written + u64::from(RATE / 500) {
                        tracing::debug!(
                            ms = (at - written) * 1000 / u64::from(RATE),
                            "audio capture: nothing played"
                        );
                        let gap = (at - written).min(max - written);
                        // A second at a time: a long idle must not take its
                        // length in memory.
                        let second = vec![0u8; RATE as usize * FRAME_BYTES];
                        let mut left = gap as usize * FRAME_BYTES;
                        while left > 0 {
                            let n = left.min(second.len());
                            file.write_all(&second[..n])?;
                            left -= n;
                        }
                        tally.gap(gap);
                        written += gap;
                    }
                    let room = ((max - written) as usize).min(frames as usize);
                    let silence;
                    let packet: &[u8] = if silent {
                        silence = vec![0u8; room * FRAME_BYTES];
                        &silence
                    } else {
                        std::slice::from_raw_parts(data, room * FRAME_BYTES)
                    };
                    file.write_all(packet)?;
                    tally.packet(packet, discontinuity, silent);
                    written += room as u64;
                    tally.dropped((frames as usize - room) as u64);
                    if discontinuity && written > 0 {
                        tracing::debug!("audio capture: discontinuity");
                    }
                }
                capture.ReleaseBuffer(frames)?;
            }
            if ended || patched.elapsed() >= Duration::from_secs(1) {
                // Valid sizes at any time: runs end by being killed.
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&wav::header(written))?;
                file.seek(SeekFrom::End(0))?;
                let _ = std::fs::write(&sidecar, tally.text());
                patched = Instant::now();
            }
            if ended || said.elapsed() >= Duration::from_secs(10) {
                tracing::info!(
                    seconds = format_args!("{:.1}", tally.frames as f64 / f64::from(RATE)),
                    packets = tally.packets,
                    discontinuities = tally.discontinuities,
                    silent_packets = tally.silent_packets,
                    gaps = tally.gaps,
                    gap_ms = tally.gap_frames * 1000 / u64::from(RATE),
                    peak = tally.peak,
                    clipped_samples = tally.clipped,
                    full = written >= max,
                    "audio capture"
                );
                said = Instant::now();
            }
            if ended {
                return Ok(());
            }
        }
    }
}

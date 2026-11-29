//! Keeps the card's clocks up between submissions (`VICTORY_CARD_AWAKE=1`, on by
//! default through `defaults.rs`; `=0` turns it off). The card stands idle half of every frame, some thirty times for
//! a millisecond or two each, while the CPU prepares the next submission. The
//! driver takes that for a light load and lowers the clocks, and what comes
//! next starts slow: a captured frame whose lists take 30 ms sent in one go
//! takes 38-40 ms with waits of 1.2-2.4 ms between its submissions
//! (`victory replay --pace`).
//!
//! One group of 64 threads counts on a compute queue, over and
//! over: it takes one or two of the card's few thousand wave slots, and the
//! card is never idle. Nothing is sent once no submission has gone out for
//! a quarter of a second (a title that stands still; not a menu, which goes on
//! drawing: the system's counter shows the compute queue at 100 % there too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// One dispatch: the loop runs as many times as the root constant says (`ITERS` is about 2 ms at full clocks: 500
/// sends a second).
const COUNT: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer Loop : register(b0) { uint iterations; };
RWByteAddressBuffer sum : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    [loop] for (uint i = 0; i < iterations; i++) x = x * 1664525u + 1013904223u;
    sum.Store(id.x * 4u, x);
}
"#;

/// Iterations of one dispatch of the loop by default.
const ITERS: u32 = 400_000;

/// The most iterations a dispatch may be asked for (about 200 ms): a longer one would keep the card past the quiet
/// time, and a title that stops submitting would see the loop run on.
const ITERS_MOST: u32 = 40_000_000;

/// [`iterations`] from the text of `VICTORY_CARD_AWAKE_ITERS`: a number from 1 to [`ITERS_MOST`], else the default.
fn iters_of(text: Option<&str>) -> u32 {
    text.and_then(|v| v.parse::<u32>().ok())
        .filter(|n| (1..=ITERS_MOST).contains(n))
        .unwrap_or(ITERS)
}

/// How long one dispatch of the loop runs (`VICTORY_CARD_AWAKE_ITERS=<n>`; 400,000 is about 2 ms). A longer one is sent
/// less often for the same time on the card: the loop's sends were 54 a frame, each an `ExecuteCommandLists`, a
/// `Signal` and a wait (0.08 core, 5.6 of the 8.4 ms a frame in the kernel, PROF1-P1). In `VICTORY_AB=..,VICTORY_CARD_AWAKE_ITERS=<n>`
/// the phases with its bit run `<n>`, the others the default.
fn iterations() -> u32 {
    crate::ab::live_value!("VICTORY_CARD_AWAKE_ITERS", u32, iters_of)
}

/// The most lengths of dispatch the loop keeps lists for.
const SETS_MOST: usize = 4;

/// Quiet this long after the last submission.
const QUIET_MS: u64 = 250;

fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// When a submission was last sent ([`now_ms`] plus one; 0: never).
static LAST: AtomicU64 = AtomicU64::new(0);

fn wanted() -> bool {
    let (last, now) = (LAST.load(Ordering::Relaxed), now_ms());
    last != 0
        && now + 1 < last + QUIET_MS
        && (mode() != Mode::ByTurns || now / TURN_MS % 2 == 1)
        // (Only while the card has nothing of ours to run: it needs no help to stay awake otherwise, and the loop's
        // dispatch holds a wave slot and a queue of its own beside the title's work.)
        && (mode() != Mode::Idle || super::card_idle())
        // (`VICTORY_AB=..,VICTORY_CARD_AWAKE_IDLE`: the same, as a switch of the A/B: in the phases with its bit the loop
        // is sent only while the card has run everything sent to it; the other phases are the default.)
        && (!crate::ab::pick("VICTORY_CARD_AWAKE_IDLE").unwrap_or(false) || super::card_idle())
        // (`VICTORY_AB=..,VICTORY_CARD_AWAKE`: off in the phases without its bit.)
        && crate::ab::pick("VICTORY_CARD_AWAKE").unwrap_or(true)
}

/// With `VICTORY_CARD_AWAKE=turns`: this long on, this long off.
const TURN_MS: u64 = 20_000;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    On,
    /// On and off by turns, to compare the two in one run (the log says when).
    ByTurns,
    /// `VICTORY_CARD_AWAKE=idle`: on only while the card has run everything sent to it (`super::card_idle`).
    Idle,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match crate::defaults::var("VICTORY_CARD_AWAKE").as_deref() {
        Ok("1") => Mode::On,
        Ok("turns") => Mode::ByTurns,
        Ok("idle") => Mode::Idle,
        _ => Mode::Off,
    })
}

/// A submission of the title's goes to `device`'s drawing queue.
pub(super) fn sent(device: &ID3D12Device) {
    if mode() == Mode::Off {
        return;
    }
    let now = now_ms();
    let before = LAST.swap(now + 1, Ordering::Relaxed);
    if mode() == Mode::ByTurns && before.saturating_sub(1) / TURN_MS != now / TURN_MS {
        tracing::info!(on = now / TURN_MS % 2 == 1, "the card is kept awake, by turns");
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Runs as long as the process does.
        std::mem::forget(start(device, wanted));
    });
}

/// The thread that keeps the card busy; it ends when this is dropped.
pub(crate) struct Awake {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keeps the card of `device` busy while `wanted`.
pub(crate) fn start(device: &ID3D12Device, wanted: impl Fn() -> bool + Send + 'static) -> Option<Awake> {
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (device, ended) = (device.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("victory-card-awake".into())
        .spawn(move || {
            if let Err(e) = run(&device, &wanted, &ended) {
                tracing::warn!(error = %e, "the card is not kept awake");
            }
        })
        .ok()?;
    Some(Awake {
        stop,
        thread: Some(thread),
    })
}

fn run(device: &ID3D12Device, wanted: &dyn Fn() -> bool, stop: &AtomicBool) -> windows::core::Result<()> {
    let code = super::compile(COUNT, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    // SAFETY: plain object creation; the code lives through the calls, the
    // root signature is inside it. Two closed lists, sent in turn, whose
    // objects live until what was sent last has run.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            ..Default::default()
        })?;
        let mut sum: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut sum,
        )?;
        let sum = sum.ok_or_else(windows::core::Error::empty)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        crate::owners::allocator(&allocator);
        // Two closed lists for each length of dispatch asked for so far, sent in turn (the one of a parity was last
        // sent two sends ago, which has run: see below).
        let make = |iterations: u32| -> windows::core::Result<Vec<Option<ID3D12CommandList>>> {
            let mut lists = Vec::new();
            for _ in 0..2 {
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
                list.SetComputeRootSignature(&root);
                list.SetComputeRoot32BitConstant(0, iterations, 0);
                list.SetComputeRootUnorderedAccessView(1, sum.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                list.Close()?;
                lists.push(Some(list.cast::<ID3D12CommandList>()?));
            }
            Ok(lists)
        };
        let mut sets: Vec<(u32, Vec<Option<ID3D12CommandList>>)> = vec![(ITERS, make(ITERS)?)];
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let mut value = 0u64;
        let mut result = Ok(());
        while !stop.load(Ordering::Relaxed) && result.is_ok() {
            if !wanted() {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            // Never more than two on the way.
            if value >= 2 && fence.GetCompletedValue() + 2 <= value {
                result = fence.SetEventOnCompletion(value - 1, event);
                if result.is_ok() {
                    WaitForSingleObject(event, 1000);
                    result = device.GetDeviceRemovedReason();
                }
                continue;
            }
            let wanted_iters = iterations();
            let at = match sets.iter().position(|(n, _)| *n == wanted_iters) {
                Some(at) => at,
                None if sets.len() < SETS_MOST => match make(wanted_iters) {
                    Ok(lists) => {
                        sets.push((wanted_iters, lists));
                        sets.len() - 1
                    }
                    Err(_) => 0,
                },
                None => 0,
            };
            queue.ExecuteCommandLists(&sets[at].1[(value % 2) as usize..][..1]);
            value += 1;
            result = queue.Signal(&fence, value);
        }
        if result.is_ok() && fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Card memory the CPU maps holds what the CPU wrote, with the card kept
    /// awake meanwhile; the thread ends when it is let go.
    #[test]
    fn mapped_card_memory_is_written_by_the_cpu_and_read_by_the_card() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let awake = start(&host.device, || true);
        assert!(awake.is_some());
        let Some((buffer, data)) = host.mapped_card_buffer(4096, true) else {
            return;
        };
        let (seen, back) = host.shared_buffer(4096).unwrap();
        // SAFETY: mappings of 4096 bytes; a list, a queue and a fence of the
        // test's own, and nothing is read before the copy has run.
        let read = unsafe {
            for i in 0..4096 {
                data.add(i).write((i * 7 + i / 251) as u8);
            }
            let device = &host.device;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&seen, 0, &buffer, 0, 4096);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // No event: returns when the fence is there.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            std::slice::from_raw_parts(back, 4096).to_vec()
        };
        assert!(read.iter().enumerate().all(|(i, &b)| b == (i * 7 + i / 251) as u8));
        drop(awake);
    }

    /// The length of a dispatch is a whole number from 1 to the most, else the default.
    #[test]
    fn the_length_of_a_dispatch_is_a_number_in_range_or_the_default() {
        assert_eq!(iters_of(None), ITERS);
        assert_eq!(iters_of(Some("1600000")), 1_600_000);
        assert_eq!(iters_of(Some("1")), 1);
        assert_eq!(iters_of(Some("0")), ITERS);
        assert_eq!(iters_of(Some("-5")), ITERS);
        assert_eq!(iters_of(Some("x")), ITERS);
        assert_eq!(iters_of(Some("")), ITERS);
        assert_eq!(iters_of(Some("40000000")), ITERS_MOST);
        assert_eq!(iters_of(Some("40000001")), ITERS);
        // The default is what the loop has always been: about 2 ms.
        assert_eq!(ITERS, 400_000);
    }

    /// The loop's source compiles, with its length in a root constant before the unordered view.
    #[test]
    fn the_loop_compiles_with_its_length_in_a_root_constant() {
        let code = crate::host::compile(COUNT, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("the loop compiles");
        assert!(!code.is_empty());
        assert!(COUNT.contains("RootConstants(num32BitConstants=1, b0), UAV(u0)"));
    }

    /// The loop runs on the card, and ends when it is told to, with every length of dispatch it keeps lists for.
    #[test]
    fn the_loop_runs_on_the_card_and_ends_when_told() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let stop = AtomicBool::new(false);
        let result = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                stop.store(true, Ordering::Relaxed);
            });
            run(&host.device, &|| true, &stop)
        });
        assert!(result.is_ok(), "{result:?}");
    }
}

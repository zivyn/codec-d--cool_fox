//! What the PCIe link carries, read from the driver (`VICTORY_PCIE_USE=1`; cardres1).
//!
//! `host::bus` says how many bytes the lists *bind* of title memory that has no side in the card's memory, an upper bound
//! of what the shaders read over the link (a range is counted whole, once per list, and a window is 4 MiB of which a draw
//! reads a few KiB). Nothing in this layer reads what the link really carries, so how many MB a frame of shader reads
//! cross it, and how close to the 6-7.9 GB/s of a PCIe 3.0 x8 link the busy stretches go, was never measured: the only
//! figures are `nvidia-smi dmon` rows of two timed runs (CARD1-T1/T2, 250 ms frames).
//!
//! This samples the driver's own counters: NVML's `nvmlDeviceGetPcieThroughput` (the bytes the card received and sent over
//! 20 ms, KB a second), every 25 ms on a thread of its own, from `nvml.dll` in System32 (the library `nvidia-smi` uses; no
//! SDK, loaded at run time, nothing happens if it is not there). The line says, per ~5 s, the mean and the spread of the
//! rate in both directions and what that is a frame. **Received (rx)** is everything the card pulls from the PC's memory:
//! shaders reading title memory that has no card side, our sends up to the card's copies (the `sends up` and `bytes of
//! submissions' own sent up` lines), texture uploads and the staging of tiles; **sent (tx)** is the fetches of the card's
//! copies for the landing, shader writes into the PC's memory and read-backs. The shaders' reads are rx less the others, which
//! the other lines of the same second give; read the line beside them, and between the phases of an A/B (`VICTORY_HEAT`).
//!
//! Cost: two driver calls every 25 ms (80 a second), on one thread, nothing on the lists' paths. A diag row, not a
//! timing row: the call is a round trip to the driver.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the link is sampled (`VICTORY_PCIE_USE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PCIE_USE").is_some_and(|v| v == "1"))
}

/// Milliseconds between two samples.
const SAMPLE_MS: u64 = 25;

/// The rate's histogram: buckets of 0.25 GB/s, the last one holds everything from 8 GB/s up.
const BUCKETS: usize = 33;
const BUCKET_GBPS: f64 = 0.25;

/// What was sampled since the last line.
struct Counts {
    n: AtomicU64,
    rx_kb: AtomicU64,
    tx_kb: AtomicU64,
    rx_max: AtomicU64,
    tx_max: AtomicU64,
    rx_hist: [AtomicU64; BUCKETS],
    failed: AtomicU64,
    /// The link's generation and width as the driver said at the last sample (0: not said).
    generation: AtomicU64,
    width: AtomicU64,
}

static COUNTS: Counts = Counts {
    n: AtomicU64::new(0),
    rx_kb: AtomicU64::new(0),
    tx_kb: AtomicU64::new(0),
    rx_max: AtomicU64::new(0),
    tx_max: AtomicU64::new(0),
    rx_hist: [const { AtomicU64::new(0) }; BUCKETS],
    failed: AtomicU64::new(0),
    generation: AtomicU64::new(0),
    width: AtomicU64::new(0),
};

/// The sums of one line.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Taken {
    pub n: u64,
    pub rx_kb: u64,
    pub tx_kb: u64,
    pub rx_max: u64,
    pub tx_max: u64,
    pub rx_hist: Vec<u64>,
    pub failed: u64,
    pub generation: u64,
    pub width: u64,
}

fn take() -> Taken {
    Taken {
        n: COUNTS.n.swap(0, Ordering::Relaxed),
        rx_kb: COUNTS.rx_kb.swap(0, Ordering::Relaxed),
        tx_kb: COUNTS.tx_kb.swap(0, Ordering::Relaxed),
        rx_max: COUNTS.rx_max.swap(0, Ordering::Relaxed),
        tx_max: COUNTS.tx_max.swap(0, Ordering::Relaxed),
        rx_hist: COUNTS
            .rx_hist
            .iter()
            .map(|b| b.swap(0, Ordering::Relaxed))
            .collect(),
        failed: COUNTS.failed.swap(0, Ordering::Relaxed),
        generation: COUNTS.generation.load(Ordering::Relaxed),
        width: COUNTS.width.load(Ordering::Relaxed),
    }
}

/// The bucket of a rate in KB a second (NVML's unit; a KB is 1000 bytes here).
pub(crate) fn bucket(kb: u64) -> usize {
    let gbps = kb as f64 / 1e6;
    ((gbps / BUCKET_GBPS) as usize).min(BUCKETS - 1)
}

/// The rate under which `q` (0 to 1) of the samples lay, GB a second: the top of the bucket the quantile falls in.
pub(crate) fn quantile(hist: &[u64], q: f64) -> f64 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let want = ((total as f64) * q).ceil().max(1.0) as u64;
    let mut seen = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        seen += c;
        if seen >= want {
            return (i + 1) as f64 * BUCKET_GBPS;
        }
    }
    hist.len() as f64 * BUCKET_GBPS
}

/// The share of the samples at or above `gbps`, percent.
pub(crate) fn share_above(hist: &[u64], gbps: f64) -> f64 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let from = ((gbps / BUCKET_GBPS) as usize).min(hist.len());
    let above: u64 = hist[from..].iter().sum();
    100.0 * above as f64 / total as f64
}

/// The text of the line for `t` over `secs` seconds and `frames` frames.
pub(crate) fn describe(t: &Taken, secs: f64, frames: f64) -> String {
    let n = t.n.max(1) as f64;
    let per_frame = |mbps: f64| mbps * secs / frames.max(1.0);
    let rx_mbps = t.rx_kb as f64 / n / 1e3;
    let tx_mbps = t.tx_kb as f64 / n / 1e3;
    let link = if t.generation > 0 {
        format!("link now gen {} x{}", t.generation, t.width)
    } else {
        "link not said".to_string()
    };
    format!(
        "PCIe use (VICTORY_PCIE_USE=1, the driver's counters over 20 ms, one sample per {SAMPLE_MS} ms, {} samples in {:.1} s, {link}): received by the card {:.0} MB/s = {:.1} MB a frame (p50 {:.2}, p95 {:.2}, highest {:.2} GB/s; {:.1} % of the samples at 4 GB/s or more, {:.1} % at 6 GB/s or more), sent by the card {:.0} MB/s = {:.1} MB a frame (highest {:.2} GB/s); {} reads failed",
        t.n,
        secs,
        rx_mbps,
        per_frame(rx_mbps),
        quantile(&t.rx_hist, 0.5),
        quantile(&t.rx_hist, 0.95),
        t.rx_max as f64 / 1e6,
        share_above(&t.rx_hist, 4.0),
        share_above(&t.rx_hist, 6.0),
        tx_mbps,
        per_frame(tx_mbps),
        t.tx_max as f64 / 1e6,
        t.failed,
    )
}

static STARTED: AtomicBool = AtomicBool::new(false);
static SINCE: Mutex<Option<Instant>> = Mutex::new(None);

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    start();
    let secs = {
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let began = since.replace(now).unwrap_or(now);
        now.duration_since(began).as_secs_f64()
    };
    let t = take();
    if t.n == 0 && t.failed == 0 {
        return;
    }
    tracing::info!("{}", describe(&t, secs, frames));
}

/// Starts the sampling thread, once.
fn start() {
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    *SINCE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    let made = std::thread::Builder::new()
        .name("victory-pcie".into())
        .spawn(sample);
    if let Err(e) = made {
        tracing::warn!("no thread for VICTORY_PCIE_USE: {e}");
    }
}

/// The sampling thread's body: opens NVML and reads the link's counters every [`SAMPLE_MS`] for the life of the process.
fn sample() {
    #[cfg(windows)]
    {
        let api = match nvml::open() {
            Ok(api) => api,
            Err(why) => {
                tracing::warn!("VICTORY_PCIE_USE=1: no PCIe counters: {why}");
                return;
            }
        };
        tracing::info!(
            "VICTORY_PCIE_USE=1: sampling the PCIe counters of {}",
            api.name
        );
        loop {
            std::thread::sleep(Duration::from_millis(SAMPLE_MS));
            match (api.rx(), api.tx()) {
                (Some(rx), Some(tx)) => note(rx, tx),
                _ => {
                    COUNTS.failed.fetch_add(1, Ordering::Relaxed);
                }
            }
            if let Some((generation, width)) = api.link() {
                COUNTS.generation.store(generation, Ordering::Relaxed);
                COUNTS.width.store(width, Ordering::Relaxed);
            }
        }
    }
}

/// One sample, KB a second received and sent.
fn note(rx_kb: u64, tx_kb: u64) {
    COUNTS.n.fetch_add(1, Ordering::Relaxed);
    COUNTS.rx_kb.fetch_add(rx_kb, Ordering::Relaxed);
    COUNTS.tx_kb.fetch_add(tx_kb, Ordering::Relaxed);
    COUNTS.rx_max.fetch_max(rx_kb, Ordering::Relaxed);
    COUNTS.tx_max.fetch_max(tx_kb, Ordering::Relaxed);
    COUNTS.rx_hist[bucket(rx_kb)].fetch_add(1, Ordering::Relaxed);
}

/// NVML, from the System32 copy, looked up at run time.
#[cfg(windows)]
mod nvml {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_void};

    type Device = *mut c_void;
    type Init = unsafe extern "C" fn() -> c_int;
    type ByIndex = unsafe extern "C" fn(c_uint, *mut Device) -> c_int;
    type Throughput = unsafe extern "C" fn(Device, c_int, *mut c_uint) -> c_int;
    type Name = unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int;
    type Link = unsafe extern "C" fn(Device, *mut c_uint) -> c_int;

    /// `nvmlPcieUtilCounter_t`: NVML_PCIE_UTIL_TX_BYTES and NVML_PCIE_UTIL_RX_BYTES.
    const TX_BYTES: c_int = 0;
    const RX_BYTES: c_int = 1;

    pub(super) struct Api {
        device: Device,
        throughput: Throughput,
        generation: Option<Link>,
        width: Option<Link>,
        pub(super) name: String,
    }

    fn symbol(module: *mut c_void, name: &CStr) -> Option<usize> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
    }

    pub(super) fn open() -> Result<Api, String> {
        use windows_sys::Win32::System::LibraryLoader::{
            LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<u16> = "nvml.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; System32 only.
        let module = unsafe {
            LoadLibraryExW(
                dll.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err("nvml.dll is not in System32".to_string());
        }
        let need = |name: &CStr| {
            symbol(module, name)
                .ok_or_else(|| format!("nvml.dll has no {}", name.to_string_lossy()))
        };
        let init = need(c"nvmlInit_v2")?;
        let by_index = need(c"nvmlDeviceGetHandleByIndex_v2")?;
        let throughput = need(c"nvmlDeviceGetPcieThroughput")?;
        // SAFETY: the signatures of NVML's C API; the library is loaded.
        let (init, by_index, throughput): (Init, ByIndex, Throughput) = unsafe {
            (
                std::mem::transmute::<usize, Init>(init),
                std::mem::transmute::<usize, ByIndex>(by_index),
                std::mem::transmute::<usize, Throughput>(throughput),
            )
        };
        // SAFETY: NVML's own init, once.
        let rc = unsafe { init() };
        if rc != 0 {
            return Err(format!("nvmlInit_v2 answered {rc}"));
        }
        let mut device: Device = std::ptr::null_mut();
        // SAFETY: an out pointer for the handle.
        let rc = unsafe { by_index(0, &mut device) };
        if rc != 0 || device.is_null() {
            return Err(format!("nvmlDeviceGetHandleByIndex_v2(0) answered {rc}"));
        }
        let name = symbol(module, c"nvmlDeviceGetName")
            .map(|f| {
                // SAFETY: the signature of NVML's C API.
                let f = unsafe { std::mem::transmute::<usize, Name>(f) };
                let mut buffer = [0 as c_char; 96];
                // SAFETY: a buffer of the length given.
                let rc = unsafe { f(device, buffer.as_mut_ptr(), buffer.len() as c_uint) };
                if rc == 0 {
                    // SAFETY: NVML NUL-terminates the name inside the buffer.
                    unsafe { CStr::from_ptr(buffer.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "device 0".to_string()
                }
            })
            .unwrap_or_else(|| "device 0".to_string());
        // SAFETY: the signatures of NVML's C API.
        let link =
            |n: &CStr| symbol(module, n).map(|f| unsafe { std::mem::transmute::<usize, Link>(f) });
        Ok(Api {
            device,
            throughput,
            generation: link(c"nvmlDeviceGetCurrPcieLinkGeneration"),
            width: link(c"nvmlDeviceGetCurrPcieLinkWidth"),
            name,
        })
    }

    impl Api {
        fn read(&self, counter: c_int) -> Option<u64> {
            let mut kb: c_uint = 0;
            // SAFETY: an out pointer; the handle is the one NVML gave.
            let rc = unsafe { (self.throughput)(self.device, counter, &mut kb) };
            (rc == 0).then_some(u64::from(kb))
        }

        /// KB a second received by the card over the last 20 ms.
        pub(super) fn rx(&self) -> Option<u64> {
            self.read(RX_BYTES)
        }

        /// KB a second sent by the card over the last 20 ms.
        pub(super) fn tx(&self) -> Option<u64> {
            self.read(TX_BYTES)
        }

        /// The link's generation and width now.
        pub(super) fn link(&self) -> Option<(u64, u64)> {
            let (generation, width) = (self.generation?, self.width?);
            let (mut g, mut w): (c_uint, c_uint) = (0, 0);
            // SAFETY: out pointers; the handle is the one NVML gave.
            let (rg, rw) = unsafe { (generation(self.device, &mut g), width(self.device, &mut w)) };
            (rg == 0 && rw == 0).then_some((u64::from(g), u64::from(w)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(samples: &[u64]) -> Vec<u64> {
        let mut h = vec![0u64; BUCKETS];
        for &kb in samples {
            h[bucket(kb)] += 1;
        }
        h
    }

    #[test]
    fn a_rate_falls_in_the_bucket_of_its_quarter_gigabyte() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(249_999), 0);
        assert_eq!(bucket(250_000), 1);
        assert_eq!(bucket(1_000_000), 4);
        assert_eq!(bucket(7_900_000), 31);
        // From 8 GB/s up (and nonsense) is the last bucket.
        assert_eq!(bucket(8_000_000), 32);
        assert_eq!(bucket(u64::from(u32::MAX)), 32);
    }

    #[test]
    fn the_quantiles_are_the_top_of_the_bucket_the_sample_falls_in() {
        // Ten samples at 1 GB/s, ten at 5 GB/s.
        let mut s = vec![1_000_000u64; 10];
        s.extend(vec![5_000_000u64; 10]);
        let h = hist(&s);
        assert_eq!(quantile(&h, 0.5), 1.25);
        assert_eq!(quantile(&h, 0.95), 5.25);
        assert_eq!(quantile(&h, 1.0), 5.25);
        assert_eq!(quantile(&hist(&[]), 0.5), 0.0);
        assert!((share_above(&h, 4.0) - 50.0).abs() < 1e-9);
        assert!((share_above(&h, 6.0) - 0.0).abs() < 1e-9);
        assert!((share_above(&h, 0.0) - 100.0).abs() < 1e-9);
        assert_eq!(share_above(&hist(&[]), 4.0), 0.0);
    }

    #[test]
    fn the_line_gives_the_rate_the_bytes_a_frame_and_the_busy_stretches() {
        // 4 samples: rx 1, 1, 3 and 7 GB/s (mean 3 GB/s), tx 0.2 GB/s; 5 s, 60 frames.
        let rx = [1_000_000u64, 1_000_000, 3_000_000, 7_000_000];
        let t = Taken {
            n: 4,
            rx_kb: rx.iter().sum(),
            tx_kb: 800_000,
            rx_max: 7_000_000,
            tx_max: 250_000,
            rx_hist: hist(&rx),
            failed: 1,
            generation: 3,
            width: 8,
        };
        let text = describe(&t, 5.0, 60.0);
        // 3 GB/s over 5 s is 15,000 MB, 250 MB a frame.
        assert!(
            text.contains("received by the card 3000 MB/s = 250.0 MB a frame"),
            "{text}"
        );
        assert!(text.contains("highest 7.00 GB/s"), "{text}");
        assert!(
            text.contains("25.0 % of the samples at 4 GB/s or more, 25.0 % at 6 GB/s or more"),
            "{text}"
        );
        assert!(
            text.contains("sent by the card 200 MB/s = 16.7 MB a frame"),
            "{text}"
        );
        assert!(text.contains("link now gen 3 x8"), "{text}");
        assert!(text.contains("1 reads failed"), "{text}");
        // Nothing sampled does not divide by zero.
        let empty = describe(
            &Taken {
                rx_hist: vec![0; BUCKETS],
                ..Taken::default()
            },
            5.0,
            0.0,
        );
        assert!(empty.contains("received by the card 0 MB/s"), "{empty}");
        assert!(empty.contains("link not said"), "{empty}");
    }

    #[test]
    fn samples_are_summed_and_taken_once() {
        // The counters are process-wide: this is the only test that touches them.
        let _ = take();
        note(2_000_000, 100_000);
        note(6_000_000, 300_000);
        let t = take();
        assert_eq!(
            (t.n, t.rx_kb, t.tx_kb, t.rx_max, t.tx_max),
            (2, 8_000_000, 400_000, 6_000_000, 300_000)
        );
        assert_eq!(t.rx_hist.iter().sum::<u64>(), 2);
        assert_eq!(take().n, 0);
    }
}

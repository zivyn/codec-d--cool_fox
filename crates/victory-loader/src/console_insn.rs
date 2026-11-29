//! Instructions the console's CPU (Zen 2) has and an Intel PC's lacks, emulated: the title's
//! code raises STATUS_ILLEGAL_INSTRUCTION on them (the title zeroes memory with a `clzero` loop at
//! its first frames), and the vectored handler steps over them here.
//!
//! Ported from XCL (github.com/ivall/xcl, GPL-2.0-only): `insn.rs` (decoder, as
//! `console_insn_decode.rs`, unchanged) and `eh.rs` `emulate_console_only`.

#[path = "console_insn_decode.rs"]
mod decode;

use decode::ConsoleOnly;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const CONTINUE_EXECUTION: i32 = -1;

/// Whether what Windows said about memory is remembered per thread (the regions it found
/// writable, the code bytes it found readable) and not asked again at every emulated
/// instruction. A query walks the pages of the region it answers for: asked from outside, it
/// took 2-9 ms in the title's heaps of 0.6-2.2 GB and 89 ms in its 6.2 GB page pool (run 30),
/// and the title zeroes blocks of them with `clzero` loops all through a frame: six of its
/// threads spent 25-78 % of their time inside that query (runs 29 and 30), about 27 s of
/// processor time in Windows per 9 s frame. On by default; `VICTORY_CLZERO_ASK=1` asks every
/// time, as before.
fn remembers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLZERO_ASK").is_none_or(|v| v != "1"))
}

/// Answers a remembered region gives before Windows is asked about it again: one freed or
/// protected meanwhile is forgotten then.
const ANSWERS: u32 = 4096;

thread_local! {
    /// The regions Windows last said are committed and writable (start, end), newest first,
    /// and the answers they gave since they were emptied.
    static WRITABLE: Cell<([(usize, usize); 4], u32)> = const { Cell::new(([(0, 0); 4], 0)) };
    /// Faulting addresses and the code bytes found readable there, newest first.
    static CODE: Cell<[(usize, usize); 8]> = const { Cell::new([(0, 0); 8]) };
}

/// Instructions emulated, the times Windows was asked about memory for them, and the bytes
/// `clzero` loops zeroed, since the start.
static EMULATED: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

/// Whether `monitorx` and `mwaitx` are replaced in the title's code the first time they fault
/// (`monitorx` by a 3-byte no-op, `mwaitx` by `pause` and a no-op), so that they never fault
/// again. Emulated, each pass of such a wait loop is two trips into Windows and back, through
/// every vectored handler, and no lighter a wait for it: the emulation does no more than
/// `pause` either, and the loop looks at its value again after it. On by default;
/// `VICTORY_PATCH_WAITS=0` emulates each time, as before.
fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_WAITS").is_none_or(|v| v != "0"))
}

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(what: ConsoleOnly) -> Option<[u8; 3]> {
    match what {
        ConsoleOnly::Monitorx => Some([0x0f, 0x1f, 0x00]),
        ConsoleOnly::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// Whether `mwaitx` is left to fault each time it is run and is answered by a wait that gets longer the longer the
/// loop has been at it (`VICTORY_WAIT_NICE=1`; off by default, and read once: the places already replaced stay so).
///
/// Replaced by `pause`, a wait loop of the title's (one thread of it spent 11 s of 30 at the window spot in one
/// such, 0.4 of a core, 20 % of all the title's processor time, with the other thread of its core slowed down by it)
/// reads its value as fast as the processor goes. On the console `mwaitx` stops the core until the line is written or
/// the time given is up; here the loop runs the whole of a wait that may be milliseconds, and takes a processor from the
/// thread that prepares the frame. Each pass that faults is a few microseconds of ours: the first [`SPIN_PASSES`] only
/// `pause` (a wait that is soon over costs what it did), the next [`YIELD_PASSES`] give the processor to any thread that
/// is waiting for one (`SwitchToThread`), after that each pass sleeps a millisecond (`Sleep(1)`: the system's timer is
/// set to 1 ms): a wait that lasts costs a few hundred microseconds of processor time and not the whole wait, at the
/// price of up to a millisecond between the write it waits for and its noticing. `monitorx` stays replaced by a no-op.
fn nice_waits() -> bool {
    // Flipped by the A/B (`VICTORY_AB` names it): the phase decides, each pass, and until the host has said how (the
    // title's first instructions) it is off.
    if nice_flips() {
        return NICE_LIVE.get().is_some_and(|read| read());
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_NICE").is_some_and(|v| v == "1"))
}

/// Whether the A/B flips `VICTORY_WAIT_NICE` while the title runs (`VICTORY_AB=10,VICTORY_WAIT_NICE,...`): then no
/// `monitorx` or `mwaitx` is replaced (a replaced one stays so: the spin cannot be given back), each pass of every
/// wait loop faults, and the arm decides what the pass does: `pause` (off: the loop spins as it does replaced, with a
/// trip into Windows added to each pass) or [`eased`] (on). So the arms differ by the ease, and the one called off is a
/// little dearer than the title as it runs without the A/B (its kernel time; its user time is the same spin).
fn nice_flips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AB").is_ok_and(|v| names_wait_nice(&v) || names_wait_addr(&v)))
}

/// Whether a `VICTORY_AB` value names `VICTORY_WAIT_NICE` as a switch (and not a longer name that starts with it).
fn names_wait_nice(ab: &str) -> bool {
    names(ab, "VICTORY_WAIT_NICE")
}

/// Whether a `VICTORY_AB` value names `VICTORY_WAIT_ADDR` as a switch.
fn names_wait_addr(ab: &str) -> bool {
    names(ab, "VICTORY_WAIT_ADDR")
}

fn names(ab: &str, switch: &str) -> bool {
    ab.split([',', ';', ' ']).any(|part| part.split('=').next().is_some_and(|name| name.trim() == switch))
}

/// What the A/B says of `VICTORY_WAIT_NICE` now (set by the host, which has the A/B: this crate has not).
static NICE_LIVE: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

/// The host tells this crate where the A/B's phase for `VICTORY_WAIT_NICE` is read ([`nice_flips`]).
pub fn wait_nice_from(read: fn() -> bool) {
    let _ = NICE_LIVE.set(read);
}

/// Whether a wait loop that has gone on for some passes waits ON THE ADDRESS it watches instead of spinning or
/// sleeping blind (`VICTORY_WAIT_ADDR=1`; live in the A/B when `VICTORY_AB` names it; off by default).
///
/// The loops are the title's `monitorx; load; compare; mwaitx(timer)` waits for a value in memory that another party
/// writes. The memory is mostly written by us (the card's writes when a list has run, `queue::Written::write`, which
/// calls `WakeByAddressAll` on the address it wrote) and the replacement of `mwaitx` by `pause` made each such wait a
/// spin of a whole core that also called `Sleep(0)` on each pass (PROF1-P1: 0.49 core, 6 % of the process, from one
/// function of the title: 0.28 in `pause`, 0.21 in `NtDelayExecution(0)`). With this on, `monitorx` is not replaced:
/// each one faults and notes the address and the 8 (or 4) bytes there, and the `mwaitx` that follows `pause`s for
/// [`ADDR_SPIN_PASSES`] passes and then blocks in `WaitOnAddress` on that address with the value it saw (1 ms at most,
/// for writes that wake nobody: a title thread's plain store), so a write of ours that wakes the address ends the wait
/// at once and a wait that lasts costs no processor time at all. A pass that finds no address it can read goes down
/// the ladder of [`eased`] (yield, then sleep).
fn addr_waits() -> bool {
    if addr_flips() {
        return ADDR_LIVE.get().is_some_and(|read| read());
    }
    addr_static()
}

fn addr_static() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_ADDR").is_some_and(|v| v == "1"))
}

fn addr_flips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AB").is_ok_and(|v| names_wait_addr(&v)))
}

/// Whether the address wait can be on at all in this run (so that no `monitorx` is replaced).
fn addr_possible() -> bool {
    addr_flips() || addr_static()
}

static ADDR_LIVE: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

/// The host tells this crate where the A/B's phase for `VICTORY_WAIT_ADDR` is read.
pub fn wait_addr_from(read: fn() -> bool) {
    let _ = ADDR_LIVE.set(read);
}

/// Passes of a wait loop that only `pause` before the address wait ([`addr_waits`]): a wait that is over within a few
/// passes costs what it did.
const ADDR_SPIN_PASSES: u32 = 8;
/// The longest one blocked pass lasts (ms), for a write that does not wake the address.
const ADDR_BLOCK_MS: u32 = 1;

/// The address a `monitorx` armed on this thread, the bytes there when it did, and how many (4 or 8).
type Armed = Option<(usize, u64, usize)>;

thread_local! {
    static ARMED: Cell<Armed> = const { Cell::new(None) };
}

/// Passes that spun, blocked and were woken, blocked and timed out, found no address and eased, since the start.
static ADDR_SPUN: AtomicU64 = AtomicU64::new(0);
static ADDR_WOKEN: AtomicU64 = AtomicU64::new(0);
static ADDR_TIMED_OUT: AtomicU64 = AtomicU64::new(0);
static ADDR_NONE: AtomicU64 = AtomicU64::new(0);

/// What `monitorx` at `address` arms: the address and what is there, if it can be read and waited on.
fn armed_at(address: usize) -> Armed {
    let size = if address.is_multiple_of(8) {
        8
    } else if address.is_multiple_of(4) {
        4
    } else {
        return None;
    };
    if !readable(address, size) {
        return None;
    }
    // SAFETY: `size` bytes at the address are readable (just asked), and it is aligned for them.
    let value = unsafe {
        if size == 8 { (address as *const u64).read() } else { u64::from((address as *const u32).read()) }
    };
    Some((address, value, size))
}

/// What a pass of an address wait does: `pass` is the number of the pass in its wait (1 for the first).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AddrStep {
    Spin,
    Block,
    /// No address to block on: the ladder of [`eased`].
    Ease,
}

fn addr_step(pass: u32, armed: bool) -> AddrStep {
    if pass <= ADDR_SPIN_PASSES {
        AddrStep::Spin
    } else if armed {
        AddrStep::Block
    } else {
        AddrStep::Ease
    }
}

/// Blocks while the `size` bytes at `address` are `value`, until a wake of that address or `ms`: true if woken.
fn block_on(address: usize, value: u64, size: usize, ms: u32) -> bool {
    use windows_sys::Win32::System::Threading::WaitOnAddress;
    // SAFETY: the address was readable when it was armed, the comparand is a local of at least `size` bytes.
    unsafe { WaitOnAddress(address as *const _, (&raw const value).cast(), size, ms) != 0 }
}

/// One `mwaitx` pass of the wait loop at `rip` when the address wait is on.
fn on_the_address(rip: usize) {
    let now = std::time::Instant::now();
    let before = WAITING.with(Cell::get);
    let pass = next_pass(before.map(|b| (b.0, b.1)), rip, before.map_or(u64::MAX, |b| now.duration_since(b.2).as_millis() as u64));
    WAITING.with(|w| w.set(Some((rip, pass, now))));
    let armed = ARMED.with(Cell::take);
    match addr_step(pass, armed.is_some()) {
        AddrStep::Spin => {
            ADDR_SPUN.fetch_add(1, Relaxed);
            std::hint::spin_loop();
        }
        AddrStep::Block => {
            let (address, value, size) = armed.expect("a block has an address");
            if block_on(address, value, size, ADDR_BLOCK_MS) {
                ADDR_WOKEN.fetch_add(1, Relaxed);
            } else {
                ADDR_TIMED_OUT.fetch_add(1, Relaxed);
            }
        }
        AddrStep::Ease => {
            ADDR_NONE.fetch_add(1, Relaxed);
            eased(rip);
        }
    }
}

/// The places of the title's code where a `monitorx` or `mwaitx` has faulted: the sampler of the title's wait loops
/// (`crate::spinsample`) asks whether a thread is at one. Filled at the first fault of each, taken as is.
static WAIT_SITES: [std::sync::atomic::AtomicUsize; 512] = [const { std::sync::atomic::AtomicUsize::new(0) }; 512];

fn note_wait_site(at: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut i = (at ^ at >> 9) % WAIT_SITES.len();
    for _ in 0..16 {
        let there = WAIT_SITES[i].load(Relaxed);
        if there == at {
            return;
        }
        if there == 0 && WAIT_SITES[i].compare_exchange(0, at, Relaxed, Relaxed).map_or_else(|now| now == at, |_| true) {
            return;
        }
        i = (i + 1) % WAIT_SITES.len();
    }
}

/// The wait instruction `rip` is in the loop of, if one: a loop that spins on `mwaitx` (`pause` in its place) is some
/// 40 bytes around it.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn wait_site_near(rip: usize) -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    WAIT_SITES.iter().map(|s| s.load(Relaxed)).find(|&at| at != 0 && rip + 64 >= at && rip <= at + 16)
}

/// Passes of a wait loop that only `pause`, then that yield, before each sleeps ([`nice_waits`]).
const SPIN_PASSES: u32 = 24;
const YIELD_PASSES: u32 = 24;
/// A loop that has not come back within this long is a new wait.
const SAME_WAIT_MS: u64 = 4;

/// What a pass of a wait loop does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ease {
    Spin,
    Yield,
    Sleep,
}

/// What pass number `pass` (1 for the first of a wait) does.
fn ease(pass: u32) -> Ease {
    if pass <= SPIN_PASSES {
        Ease::Spin
    } else if pass <= SPIN_PASSES + YIELD_PASSES {
        Ease::Yield
    } else {
        Ease::Sleep
    }
}

/// The pass number of a wait loop that comes back to `rip`, after `before` (the place and pass of the thread's last
/// one) and `since` ms since it: the next of the same wait, or the first of a new one.
fn next_pass(before: Option<(usize, u32)>, rip: usize, since_ms: u64) -> u32 {
    match before {
        Some((at, pass)) if at == rip && since_ms <= SAME_WAIT_MS => pass.saturating_add(1),
        _ => 1,
    }
}

thread_local! {
    /// The place, pass and time of this thread's last `mwaitx` that was eased.
    static WAITING: Cell<Option<(usize, u32, std::time::Instant)>> = const { Cell::new(None) };
}

/// Passes eased by a yield and by a sleep, since the start.
static YIELDED: AtomicU64 = AtomicU64::new(0);
static SLEPT: AtomicU64 = AtomicU64::new(0);

/// One pass of the wait loop at `rip`: as long as it has lasted, so the wait it stands for costs.
fn eased(rip: usize) {
    use windows_sys::Win32::System::Threading::{Sleep, SwitchToThread};
    let now = std::time::Instant::now();
    let before = WAITING.with(Cell::get);
    let pass = next_pass(before.map(|b| (b.0, b.1)), rip, before.map_or(u64::MAX, |b| now.duration_since(b.2).as_millis() as u64));
    WAITING.with(|w| w.set(Some((rip, pass, now))));
    match ease(pass) {
        Ease::Spin => std::hint::spin_loop(),
        Ease::Yield => {
            YIELDED.fetch_add(1, Relaxed);
            // SAFETY: a plain call.
            unsafe { SwitchToThread() };
        }
        Ease::Sleep => {
            SLEPT.fetch_add(1, Relaxed);
            // SAFETY: a plain call.
            unsafe { Sleep(1) };
        }
    }
}

/// Whether a `clzero` loop ([`ConsoleOnly::ClzeroLoop`]) is replaced the first time it faults
/// by a jump to the same loop with plain stores ([`clzero_stub`]). Run cpu-5 (the dorm): 25,000
/// exceptions a second, 2,100 a frame, at five such loops of one function of the title, for
/// some kilobytes each; ten times what the wait instructions raised. On by default;
/// `VICTORY_PATCH_CLZERO=0` emulates each time, as before.
fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_CLZERO").is_none_or(|v| v != "0"))
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The `clzero` loop of 12 bytes at `at` with plain stores, as code at `stub`: every register
/// and the flags come out as the loop leaves them. `cmp` is its `cmp rax, reg` (3 bytes, the
/// register not `rax`), `None` for another form. (The scratch register is saved on the stack
/// and back before the compare, whose register it may be.)
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c) || cmp[1] != 0x39 || cmp[2] & 0xc7 != 0xc0 || (cmp[0] == 0x48 && cmp[2] == 0xc0) {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// Room for [`clzero_stub`]s near the title's code: where it is and the bytes used.
static STUBS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);
pub(crate) const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
pub(crate) fn near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: reserves free memory at that address or fails.
        let got = unsafe { VirtualAlloc(place as *const _, STUBS_LEN, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        (got != 0).then_some(got)
    })
}

/// Replaces the `clzero` loop at `at`, whose 12 bytes are `code`: whether it did.
///
/// No thread is ever inside the loop's other instructions (the emulation does the whole loop
/// in one), so the five bytes of the jump may take the place of two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if stubs.is_none() {
        *stubs = near(at).map(|place| (place, 0));
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let stub = *place + *used;
    let (Some(body), Some(jump)) = (clzero_stub(at, stub, [x, y, z]), jump(at, stub)) else {
        return false;
    };
    if *used + body.len() > STUBS_LEN || (at & 15) + 5 > 16 {
        return false;
    }
    // SAFETY: inside the memory made for it, which nothing runs yet; then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        *used += body.len().next_multiple_of(16);
        patch(at, [a, b, c, d, e], jump)
    }
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// One thread at a time changes code: a second one would take the first one's loosened
/// protection for the page's own.
static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Replaces the bytes at `at`, which are `was`, by `patch`, in one store that other threads
/// see whole: whether they are replaced now (not where they cross 16 aligned bytes, or the page
/// cannot be written).
///
/// # Safety
/// `at` is in code that stays mapped, and `patch` does for it what `was` does.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if (at & 15) + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // What is there (zeros are replaced by zeros).
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                // (Another thread's fault at the same place: done already.)
                break true;
            }
            let Some(new) = (bytes == was).then(|| with_patch(now, at, &patch)).flatten() else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, new, SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        done
    }
}

/// Diagnostics: how often each place in the title's code raises one of these exceptions, the
/// busiest logged every five seconds.
#[cfg(feature = "diagnostics")]
mod sites {
    use super::{AtomicU64, Relaxed};
    use std::sync::atomic::AtomicUsize;

    /// Address, what is there (an index into [`NAMES`]), exceptions since the last line.
    static SITES: [(AtomicUsize, AtomicUsize, AtomicU64); 512] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 512];
    const NAMES: [&str; 8] = ["other", "clwb", "monitorx", "mwaitx", "clzero", "clzero loop", "rdpru", "extrq/insertq"];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static PATCHED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn patched() {
        PATCHED.fetch_add(1, Relaxed);
    }

    pub(super) fn count(at: usize, what: super::ConsoleOnly) {
        use super::ConsoleOnly as C;
        let kind = match what {
            C::Clwb => 1,
            C::Monitorx => 2,
            C::Mwaitx => 3,
            C::Clzero => 4,
            C::ClzeroLoop { .. } => 5,
            C::Rdpru => 6,
            C::Extrq { .. } | C::Insertq { .. } => 7,
            _ => 0,
        };
        let mut i = (at ^ at >> 9) % SITES.len();
        for _ in 0..8 {
            let s = &SITES[i];
            let there = s.0.compare_exchange(0, at, Relaxed, Relaxed).unwrap_or_else(|there| there);
            if there == 0 || there == at {
                s.1.store(kind, Relaxed);
                s.2.fetch_add(1, Relaxed);
                break;
            }
            i = (i + 1) % SITES.len();
        }
        // Now and then: is a line due? Never waited for.
        if let Ok(mut last) = LAST.try_lock() {
            let since = *last.get_or_insert_with(std::time::Instant::now);
            if since.elapsed().as_secs() >= 5 {
                let s = since.elapsed().as_secs_f64();
                *last = Some(std::time::Instant::now());
                drop(last);
                line(s);
            }
        }
    }

    fn line(seconds: f64) {
        let mut all: Vec<(u64, usize, usize)> =
            SITES.iter().map(|s| (s.2.swap(0, Relaxed), s.0.load(Relaxed), s.1.load(Relaxed))).filter(|s| s.0 > 0).collect();
        all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let mut kinds = [0u64; NAMES.len()];
        for s in &all {
            kinds[s.2] += s.0;
        }
        let kinds: Vec<String> = NAMES
            .iter()
            .zip(kinds)
            .filter(|(_, n)| *n > 0)
            .map(|(name, n)| format!("{name} {:.0}", n as f64 / seconds))
            .collect();
        let top: Vec<String> =
            all.iter().take(8).map(|s| format!("{:#x} {} {:.0}", s.1, NAMES[s.2], s.0 as f64 / seconds)).collect();
        tracing::info!(
            "console CPU instructions that fault, a second: {}; places replaced so far: {}; passes of waits eased (VICTORY_WAIT_NICE) by a yield {}, by a sleep {}; passes of address waits (VICTORY_WAIT_ADDR) spun {}, blocked and woken {}, blocked and timed out {}, with no address {}; the busiest places: {}",
            kinds.join(", "),
            PATCHED.load(Relaxed),
            super::YIELDED.load(Relaxed),
            super::SLEPT.load(Relaxed),
            super::ADDR_SPUN.load(Relaxed),
            super::ADDR_WOKEN.load(Relaxed),
            super::ADDR_TIMED_OUT.load(Relaxed),
            super::ADDR_NONE.load(Relaxed),
            top.join(", ")
        );
    }
}

fn readable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    found && m.State == MEM_COMMIT && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

fn writable(va: usize, bytes: usize) -> bool {
    writable_to(va, va + bytes) == Some(va + bytes)
}

/// Where the committed, writable memory that `va` lies in ends, at most `end`; None if `va`
/// is not in such memory. A region found is remembered ([`remembers`]).
/// shortcut: a remembered region that was freed or protected since is written all the same
/// for up to [`ANSWERS`] answers: the write then faults inside the handler, which the guard
/// on view memory opens as it does any write, and which is a crash otherwise (as the
/// unchecked single-line emulation behind this one already is).
fn writable_to(va: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery};
    let remember = remembers();
    if remember {
        let (regions, answers) = WRITABLE.with(Cell::get);
        if let Some(&(_, to)) = regions.iter().find(|&&(from, to)| from <= va && va < to) {
            let next = if answers >= ANSWERS { ([(0, 0); 4], 0) } else { (regions, answers + 1) };
            WRITABLE.with(|w| w.set(next));
            return Some(to.min(end));
        }
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 {
        return None;
    }
    let (from, to) = (m.BaseAddress as usize, m.BaseAddress as usize + m.RegionSize);
    if remember {
        WRITABLE.with(|w| {
            let (mut regions, answers) = w.get();
            regions.rotate_right(1);
            regions[0] = (from, to);
            w.set((regions, answers));
        });
    }
    Some(to.min(end))
}

/// An illegal instruction at `ctx.Rip`: a console-only one is emulated and stepped over
/// (`CONTINUE_EXECUTION`); anything else returns 0 (the crash report and the title's handlers
/// see it).
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip as usize;
    // The same few instructions fault again and again: their bytes are asked about once.
    let known = if remembers() { CODE.with(Cell::get) } else { [(0, 0); 8] };
    let n = match known.iter().find(|&&(at, n)| at == rip && n > 0) {
        Some(&(_, n)) => n,
        None => {
            if !readable(rip, 1) {
                return 0;
            }
            let n = (1..=16).rev().find(|&n| readable(rip, n)).unwrap_or(0);
            if remembers() {
                let mut known = known;
                known.rotate_right(1);
                known[0] = (rip, n);
                CODE.with(|c| c.set(known));
            }
            n
        }
    };
    // SAFETY: `n` bytes at `rip` are readable.
    let code = unsafe { std::slice::from_raw_parts(rip as *const u8, n) };
    let Some((what, len)) = decode::decode(code) else { return 0 };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock()
        && !seen.contains(&std::mem::discriminant(&what))
    {
        seen.push(std::mem::discriminant(&what));
        if what != ConsoleOnly::Ud2 {
            tracing::warn!(instruction = ?what, at = format_args!("{rip:#x}"), "a console CPU instruction this CPU lacks: emulated (logged once)");
        }
    }
    #[cfg(feature = "diagnostics")]
    if what != ConsoleOnly::Ud2 {
        sites::count(rip, what);
    }
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            // nothing to write back on the PC: patched to NOPs, no exception next time
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mut old = 0u32;
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the instruction's own bytes, made writable for the patch and restored.
            unsafe {
                if VirtualProtect(rip as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) != 0 {
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    VirtualProtect(rip as *const _, len, old, &mut old);
                }
            }
        }
        ConsoleOnly::Monitorx | ConsoleOnly::Mwaitx => {
            // `VICTORY_WAIT_NICE`: a `mwaitx` is not replaced, so that each pass is answered by `eased`.
            let eases = what == ConsoleOnly::Mwaitx && nice_waits();
            note_wait_site(rip);
            // Without a prefix, so 3 bytes: replaced, the next pass does not fault.
            if len == 3
                && patches_waits()
                && !eases
                && !nice_flips()
                && !addr_possible()
                && let Some(new) = wait_patch(what)
                // SAFETY: the title's code, where the instruction just faulted; both
                // replacements are waits that wait for nothing, as the emulation is.
                && unsafe { patch(rip, [code[0], code[1], code[2]], new) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            if addr_possible() && addr_waits() {
                // `VICTORY_WAIT_ADDR`: `monitorx` notes the address, `mwaitx` waits on it (after a few passes).
                if what == ConsoleOnly::Monitorx {
                    ARMED.with(|a| a.set(armed_at(ctx.Rax as usize)));
                    std::hint::spin_loop();
                } else {
                    on_the_address(rip);
                }
            } else if eases {
                eased(rip);
            } else {
                std::hint::spin_loop();
            }
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67) the line is at EAX, zero-extended
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if !writable(line, 64) {
                return 0; // the real instruction faults there too
            }
            // SAFETY: the 64-byte line is committed and writable.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            // the whole `clzero; add rax,40h; cmp rax,end; jb` loop at once
            // (and not again: the next time it is plain stores)
            if len == 12
                && patches_clzero()
                // SAFETY: the title's code, where the loop's first instruction just faulted.
                && unsafe { patch_clzero(rip, &code[..12]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            let regs: [u64; 16] = [
                ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
            ];
            let end = regs[end_reg as usize & 15] as usize;
            let start = ctx.Rax as usize;
            // A pass zeroes the whole line `rax` is in, wherever in it, and the test comes
            // after it: lines are zeroed past an `end` inside one, and one is for an `end`
            // not above the start. (The bytes from `start` to `end` were, `rax` came out as
            // `end`, and the flags stayed what they were.)
            const MOST: usize = (2 << 30) / 64;
            let wanted = if end > start { (end - start).div_ceil(64) } else { 1 };
            let passes = wanted.min(MOST);
            let first = start & !63;
            let Some(stop) = first.checked_add(passes * 64) else { return 0 };
            // Region by region: a block may lie across several (the title's pages are
            // mapped one view each), and one answer for all of it was a refusal, after
            // which every 64-byte line took an exception of its own.
            let mut at = first;
            while at < stop {
                let Some(to) = writable_to(at, stop) else { break };
                // SAFETY: committed and writable from `at` to `to`.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                at = to;
            }
            let done = (at - first) / 64;
            if done == 0 {
                return 0;
            }
            ZEROED.fetch_add((done * 64) as u64, Relaxed);
            ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
            if done < wanted {
                // What follows is not writable (or the block is huge): the loop goes on
                // there (the same instruction again), where the real one faults too.
                return CONTINUE_EXECUTION;
            }
            ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS | crate::crash::cmp_flags(ctx.Rax, end as u64);
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v) };
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() } as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13,
                &mut ctx.R14, &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one is zeroed, as a Zen 5 does
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            // SAFETY: the context's XMM registers (CONTEXT_FLOATING_POINT is captured for exceptions).
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::extrq(d.Low, len, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            // SAFETY: as above.
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let s = x[src as usize & 15];
            let (len, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (len, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::insertq(d.Low, s.Low, len, idx);
            d.High = 0;
        }
    }
    ctx.Rip += len as u64;
    // How often this runs at all (each one is an exception: a trip into Windows and back).
    let emulated = EMULATED.fetch_add(1, Relaxed) + 1;
    if emulated >= 1 << 16 && emulated.is_power_of_two() {
        tracing::info!(
            emulated,
            asked = ASKED.load(Relaxed),
            zeroed_mb = ZEROED.load(Relaxed) >> 20,
            "console CPU instructions emulated so far, the times Windows was asked about memory for them, and what clzero loops zeroed"
        );
    }
    CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait loop spins first, then yields, then sleeps; a pass at another place or after a pause is a new wait.
    #[test]
    fn a_wait_that_goes_on_is_eased_in_steps_and_a_new_wait_starts_again() {
        assert_eq!(ease(1), Ease::Spin);
        assert_eq!(ease(SPIN_PASSES), Ease::Spin);
        assert_eq!(ease(SPIN_PASSES + 1), Ease::Yield);
        assert_eq!(ease(SPIN_PASSES + YIELD_PASSES), Ease::Yield);
        assert_eq!(ease(SPIN_PASSES + YIELD_PASSES + 1), Ease::Sleep);
        assert_eq!(ease(u32::MAX), Ease::Sleep);
        // The first pass of a thread, the next of the same place, a sleep's worth of time between them.
        assert_eq!(next_pass(None, 0x1000, 0), 1);
        assert_eq!(next_pass(Some((0x1000, 1)), 0x1000, 0), 2);
        assert_eq!(next_pass(Some((0x1000, 60)), 0x1000, SAME_WAIT_MS), 61);
        // Another place, or longer than a sleep and a bit since: a new wait.
        assert_eq!(next_pass(Some((0x1000, 60)), 0x2000, 0), 1);
        assert_eq!(next_pass(Some((0x1000, 60)), 0x1000, SAME_WAIT_MS + 1), 1);
        // The count does not wrap.
        assert_eq!(next_pass(Some((7, u32::MAX)), 7, 0), u32::MAX);
    }

    /// A thread that runs a wait loop through `eased` spends little processor time once the loop has gone on for a while,
    /// and the wait it stands for still ends (the loop looks again after each pass).
    #[test]
    fn a_long_wait_costs_a_few_passes_of_processor_time_and_not_the_whole_wait() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::{Acquire, Relaxed, Release}};
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        let counted = std::sync::Arc::new(AtomicU32::new(0));
        // The time the wait is measured from is taken before the thread is started: a thread that is slow to
        // start (a runner busy with the other tests) must not make the wait shorter than the 300 ms the
        // main thread gave it.
        let begun = std::time::Instant::now();
        let waiter = {
            let (flag, counted) = (flag.clone(), counted.clone());
            std::thread::spawn(move || {
                let mut passes = 0u32;
                while !flag.load(Acquire) {
                    eased(0x4242);
                    passes += 1;
                    counted.store(passes, Relaxed);
                }
                (begun.elapsed(), passes)
            })
        };
        // The wait goes on for 300 ms and until it has made the passes that ease it (a loaded runner may give the
        // thread few turns in 300 ms), for up to a minute.
        while (begun.elapsed() < std::time::Duration::from_millis(300)
            || counted.load(Relaxed) <= SPIN_PASSES + YIELD_PASSES + 8)
            && begun.elapsed() < std::time::Duration::from_secs(60)
        {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        flag.store(true, Release);
        let (took, passes) = waiter.join().unwrap();
        assert!(took >= std::time::Duration::from_millis(300), "{took:?}");
        // A spinning loop makes millions of passes in 300 ms; this one slept from its 49th on, a pass a millisecond or
        // two (and a new wait, after a gap, has its spins and yields again: some tens of passes a few milliseconds).
        let ms = took.as_millis() as u32;
        assert!(passes < 20 * ms + 200, "{passes} passes in {took:?}");
        assert!(passes > SPIN_PASSES + YIELD_PASSES, "{passes} passes");
    }

    /// The A/B's list names the switch whole: not a longer name that starts with it, and with or without a value.
    #[test]
    fn the_ab_list_is_read_for_the_wait_switch_by_whole_names() {
        assert!(names_wait_nice("10,VICTORY_WAIT_NICE,VICTORY_ONE_PASS"));
        assert!(names_wait_nice("10, VICTORY_ONE_PASS, VICTORY_WAIT_NICE=1"));
        assert!(names_wait_nice("VICTORY_WAIT_NICE"));
        assert!(!names_wait_nice("10,VICTORY_WAIT_NICE_MORE,VICTORY_ONE_PASS"));
        assert!(!names_wait_nice("10,VICTORY_ONE_PASS"));
        assert!(!names_wait_nice(""));
    }

    #[test]
    fn the_ab_list_is_read_for_the_address_switch_by_whole_names() {
        assert!(names_wait_addr("10,VICTORY_WAIT_ADDR,VICTORY_ONE_PASS"));
        assert!(names_wait_addr("VICTORY_WAIT_ADDR=1"));
        assert!(!names_wait_addr("10,VICTORY_WAIT_ADDRESS,VICTORY_WAIT_NICE"));
        assert!(!names_wait_addr(""));
        // (The two switches are told apart.)
        assert!(!names_wait_nice("VICTORY_WAIT_ADDR") && !names_wait_addr("VICTORY_WAIT_NICE"));
    }

    /// An address wait spins its first passes, then blocks on the address it was armed with, and goes down the ladder of
    /// the eased waits when there is none.
    #[test]
    fn an_address_wait_spins_first_then_blocks_or_eases() {
        assert_eq!(addr_step(1, true), AddrStep::Spin);
        assert_eq!(addr_step(ADDR_SPIN_PASSES, true), AddrStep::Spin);
        assert_eq!(addr_step(ADDR_SPIN_PASSES + 1, true), AddrStep::Block);
        assert_eq!(addr_step(u32::MAX, true), AddrStep::Block);
        assert_eq!(addr_step(ADDR_SPIN_PASSES, false), AddrStep::Spin);
        assert_eq!(addr_step(ADDR_SPIN_PASSES + 1, false), AddrStep::Ease);
    }

    /// `monitorx` arms an aligned address with what is there; one that is not aligned for 4 bytes, or not readable, is
    /// no address to wait on.
    #[test]
    fn monitorx_arms_what_it_can_wait_on() {
        let words = Box::new([0x1122_3344_5566_7788u64, 7]);
        let at = words.as_ptr() as usize;
        assert_eq!(armed_at(at), Some((at, 0x1122_3344_5566_7788, 8)));
        // A 4-byte word that is not on an 8-byte boundary is waited on by its 4 bytes.
        let halves = Box::new([1u32, 0xAABB_CCDD, 3, 4]);
        let odd = (halves.as_ptr() as usize + 4) & !3;
        let odd = if odd.is_multiple_of(8) { odd + 4 } else { odd };
        assert_eq!(armed_at(odd), Some((odd, u64::from(unsafe { (odd as *const u32).read() }), 4)));
        assert_eq!(armed_at(at + 1), None);
        assert_eq!(armed_at(0x10), None);
    }

    /// A wait on an address ends at once when the address is woken (the card's writes do), and at its time when not.
    #[test]
    fn a_wait_on_an_address_ends_at_a_wake_and_at_its_time() {
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::System::Threading::WakeByAddressAll;
        static CELL: AtomicU64 = AtomicU64::new(5);
        let at = CELL.as_ptr() as usize;
        // Not woken: the time is up.
        // (A futex may return for no reason with the cell as it was, as Rust's own do not mind: it is waited
        // on again, within the 20 ms the first wait was given.)
        let t = std::time::Instant::now();
        let (mut woke, mut early) = (block_on(at, 5, 8, 20), 0);
        while woke && CELL.load(Relaxed) == 5 && t.elapsed() < std::time::Duration::from_millis(20) && early < 1000 {
            early += 1;
            woke = block_on(at, 5, 8, 20u32.saturating_sub(t.elapsed().as_millis() as u32).max(1));
        }
        assert!(!woke && t.elapsed() >= std::time::Duration::from_millis(10), "woke {woke} after {:?} ({early} early returns)", t.elapsed());
        // A value that is not the one given: back at once.
        assert!(block_on(at, 6, 8, 5000));
        // Woken by a write and a wake from another thread.
        let waker = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            CELL.store(9, Relaxed);
            // SAFETY: a wake of an address.
            unsafe { WakeByAddressAll(at as *const _) };
        });
        let t = std::time::Instant::now();
        assert!(block_on(at, 5, 8, 5000));
        assert!(t.elapsed() < std::time::Duration::from_millis(2500), "{:?}", t.elapsed());
        waker.join().unwrap();
    }

    /// A place is remembered once, however often it faults, and a loop around it is found from any of its bytes.
    #[test]
    fn a_place_that_faulted_is_found_from_the_loop_around_it() {
        note_wait_site(0x7ff6_1234_5000);
        note_wait_site(0x7ff6_1234_5000);
        note_wait_site(0x7ff6_1234_9000);
        assert_eq!(WAIT_SITES.iter().filter(|s| s.load(Relaxed) == 0x7ff6_1234_5000).count(), 1);
        assert_eq!(wait_site_near(0x7ff6_1234_5000 - 30), Some(0x7ff6_1234_5000));
        assert_eq!(wait_site_near(0x7ff6_1234_5000 + 10), Some(0x7ff6_1234_5000));
        assert_eq!(wait_site_near(0x7ff6_1234_9000), Some(0x7ff6_1234_9000));
        assert_eq!(wait_site_near(0x7ff6_1234_7000), None);
    }

    #[test]
    fn wait_instructions_are_replaced_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(new.to_le_bytes(), [1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16]);
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(with_patch(word, 0x100e, &[0; 3]).is_none(), "crosses into the next sixteen");
    }

    /// `monitorx; mwaitx; ret` in a page of its own: each is replaced at its first fault,
    /// and the page is protected as before.
    #[test]
    fn a_wait_faults_once_and_the_page_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect, VirtualQuery,
        };
        // SAFETY: memory of our own, read, written and run within its page.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
            // The first over the end of its aligned eight bytes, as the title's is; and one
            // over the end of its sixteen (at 46), which is left alone.
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(6), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(46), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let at = page as usize;
            let mut context: CONTEXT = std::mem::zeroed();
            for rip in [at + 6, at + 9, at + 46] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, rip as u64 + 3);
            }
            if patches_waits() {
                let now = std::slice::from_raw_parts(page.add(6), 7);
                assert_eq!(now, [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
                // They run now.
                let run: extern "system" fn() = std::mem::transmute(page.add(6));
                run();
                // A second thread that faulted at the same place meanwhile.
                assert!(patch(at + 6, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]));
                assert!(!patch(at + 46, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]), "crosses its sixteen bytes");
            }
            assert_eq!(std::slice::from_raw_parts(page.add(46), 3), [0x0f, 0x01, 0xfa]);
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// `clzero` loops run as plain stores: the lines they name are zero and no other byte,
    /// and the pointer, the scratch register and the flags come out as from the loop.
    #[test]
    fn a_clzero_loop_becomes_plain_stores() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // Against rdx (rm rax, reg rdx) and against rcx, the scratch register.
        for (cmp, by) in [([0x48, 0x39, 0xd0], 2), ([0x48, 0x39, 0xc8], 1), ([0x4c, 0x39, 0xc0], 8)] {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                // A function of (start, end): the start in rax, the end in its register, the
                // loop at 16, and what rax became.
                let mut head = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
                match by {
                    1 => head.extend([0x48, 0x89, 0xd1]),  // mov rcx, rdx
                    8 => head.extend([0x49, 0x89, 0xd0]),  // mov r8, rdx
                    _ => {}
                }
                head.resize(16, 0x90);
                let mut code = head;
                code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
                code.extend(cmp);
                code.extend([0x72, 0xf4]);
                code.push(0xc3);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                // The fault itself: emulated whole, and replaced.
                context.Rip = page as u64 + 16;
                context.Rax = first as u64;
                context.Rdx = first as u64 + 128;
                context.Rcx = context.Rdx;
                context.R8 = context.Rdx;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!((context.Rip, context.Rax), (page as u64 + 28, first as u64 + 128));
                if patches_clzero() {
                    assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump");
                    block.fill(0xaa);
                    let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                    // From inside a line to inside the third: whole lines, one past the end.
                    assert_eq!(run(first + 8, first + 130), first + 8 + 128);
                    let at = first - base;
                    assert!(block[at..at + 128].iter().all(|&b| b == 0));
                    assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
                    // An end at the start: one line.
                    block.fill(0xaa);
                    assert_eq!(run(first, first), first + 64);
                    assert!(block[at..at + 64].iter().all(|&b| b == 0) && block[at + 64] == 0xaa);
                }
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(), "against rax itself");
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }
}

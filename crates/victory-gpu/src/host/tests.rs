/// A list of ours is found by its name, with the debug layer's note or not.
#[cfg(feature = "diagnostics")]
#[test]
fn a_list_is_found_by_the_number_in_its_name() {
    assert_eq!(super::list_number("victory host list 7"), Some(7));
    assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
    assert_eq!(super::list_number("victory host list 7x"), None);
    assert_eq!(super::list_number("victory host list 7 x"), None);
    assert_eq!(super::list_number("another list 7"), None);
    assert_eq!(super::list_number(""), None);
}

/// What is there of a range some of whose pages are not: those bytes,
/// counted, and zeros for the rest, whatever the buffer held.
#[test]
fn what_is_there_is_read_and_the_rest_is_zeros() {
    use windows_sys::Win32::System::Memory::*;
    const SIZE: usize = 0x8_0000;
    // SAFETY: a reservation of ours; only committed pages are written.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
        for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
            assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.add(from).write_bytes(0x5a, len);
        }
        // From an address inside a page, as textures are packed.
        let mut out = vec![0x77u8; SIZE - 0x300];
        assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
        for (i, &b) in out.iter().enumerate() {
            let from = i + 0x300;
            let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
            assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
        }
        // All there: one read.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
        assert!(out.iter().all(|&b| b == 0x5a));
        // Nothing there.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
        assert!(out.iter().all(|&b| b == 0));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Zeros for a title destination that went meanwhile are no fault.
#[test]
fn zeros_where_nothing_is_are_lost() {
    use windows_sys::Win32::System::Memory::*;
    // SAFETY: a reservation of ours, its first page committed.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(7, 4096);
        super::zero(at, 4096);
        assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
        super::zero(at.add(4096), 4096);
        VirtualFree(at.cast(), 0, MEM_RELEASE);
    }
}

#[test]
fn sparse_copies_preserve_islands_and_observe_remaps() {
    use windows_sys::Win32::System::Memory::*;
    const N: usize = 5 << 16;
    // SAFETY: we reserve a private region, commit selected pages inside it,
    // and only directly access the pages while they are writable.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        let mut expected = vec![0; N];
        for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
            let at = base.add(offset);
            assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
            at.write_bytes(value, 4096);
            expected[offset..offset + 4096].fill(value);
        }
        for remap in [false, true] {
            if remap {
                let mut old = 0;
                assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                expected[..4096].fill(0);
                let at = base.add(1 << 16);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(0xc7, 4096);
                expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
            }
            let mut out = vec![0xee; N];
            super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
            assert_eq!(out[27..N - 27], expected[27..N - 27]);
            assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
        }
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

use super::*;

#[test]
fn warp_adapter_accepts_only_software() {
    // This probes DXGI without creating a D3D12 device or running a title.
    // SAFETY: plain DXGI adapter queries.
    let raw = unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
        else {
            return;
        };
        factory.EnumWarpAdapter::<IDXGIAdapter>()
    };
    let Ok(raw) = raw else { return };
    // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
    // IDXGIAdapter1; `raw` owns that interface.
    let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
    eprintln!(
        "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
        desc.VendorId, desc.Flags
    );
    assert_eq!(
        warp_adapter().is_ok(),
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
    );
}

/// `VICTORY_RETIRE_BATCH`: what a thread kept to retire goes to the line whole and in order, and a batch that is
/// dropped puts what it holds in the line of everyone's (nothing of it is lost with the thread).
#[test]
fn a_retire_batch_goes_to_the_line_whole_and_in_order() {
    use super::{Retired, RetireBatch};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    struct Marker(u64);
    impl Drop for Marker {
        fn drop(&mut self) {
            DROPPED.fetch_add(1, Ordering::SeqCst);
        }
    }
    let mut line: VecDeque<(u64, Retired)> = VecDeque::new();
    // The line has one in it already, of another thread's.
    line.push_back((3, Retired::Any(Box::new(Marker(100)))));
    let mut batch = RetireBatch(Vec::new());
    for n in 0..40u64 {
        batch.0.push((4 + n / 10, Retired::Any(Box::new(Marker(n)))));
    }
    assert_eq!(batch.flush_into(&mut line), 40);
    assert!(batch.0.is_empty());
    assert_eq!(line.len(), 41);
    // In the order of the batch, after the one that was there; `bury` takes from the front those that are done.
    let at: Vec<u64> = line.iter().map(|(at, _)| *at).collect();
    assert_eq!(at[0], 3);
    assert!(at[1..].windows(2).all(|w| w[0] <= w[1]));
    for (i, (_, kept)) in line.iter().enumerate().skip(1) {
        let Retired::Any(any) = kept else { panic!("kept as it was") };
        assert_eq!(any.downcast_ref::<Marker>().expect("a marker").0, i as u64 - 1);
    }
    // Nothing was dropped on the way.
    assert_eq!(DROPPED.load(Ordering::SeqCst), 0);
    // An empty batch is nothing, and a flush twice does not repeat.
    assert_eq!(batch.flush_into(&mut line), 0);
    assert_eq!(line.len(), 41);
    // They are dropped when the line is, once each.
    drop(line);
    assert_eq!(DROPPED.load(Ordering::SeqCst), 41);
}

/// `VICTORY_STEP_VIEWS`: inside a retire scope a thread keeps what it retires and puts it in the line when the scope
/// ends, with the number each was retired at (nothing is dropped, nothing waits for a smaller number), and the thread is
/// as it was before: one that batches already goes on doing so.
#[test]
fn a_retire_scope_puts_what_the_thread_kept_in_the_line_when_it_ends() {
    use super::{RETIRE_BATCH, RETIRE_HERE, RETIRED, Retired};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    struct Marker;
    impl Drop for Marker {
        fn drop(&mut self) {
            DROPPED.fetch_add(1, Ordering::SeqCst);
        }
    }
    // A number no submission reaches: nothing of ours is buried by the others of the test run.
    const AT: u64 = u64::MAX - 11;
    let is_ours = |at: u64, kept: &Retired| at == AT && matches!(kept, Retired::Any(any) if any.is::<Marker>());
    let in_line = || -> usize { RETIRED.iter().map(|q| q.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(at, kept)| is_ours(*at, kept)).count()).sum() };
    let batching = || RETIRE_HERE.with(std::cell::Cell::get);
    assert!(!batching());
    {
        let _scope = super::retire_scope();
        assert!(batching());
        RETIRE_BATCH.with(|batch| {
            let mut batch = batch.borrow_mut();
            for _ in 0..5 {
                batch.0.push((AT, Retired::Any(Box::new(Marker))));
            }
        });
        // Kept by the thread, not in the line, not dropped.
        assert_eq!((in_line(), DROPPED.load(Ordering::SeqCst)), (0, 0));
        {
            // A scope within: the thread goes on batching when it ends, and what it kept is in the line.
            let _inner = super::retire_scope();
            assert!(batching());
        }
        assert!(batching());
        assert_eq!(in_line(), 5);
        RETIRE_BATCH.with(|batch| batch.borrow_mut().0.push((AT, Retired::Any(Box::new(Marker)))));
    }
    assert!(!batching());
    assert_eq!((in_line(), DROPPED.load(Ordering::SeqCst)), (6, 0), "all in the line, in the number they were retired at, none dropped");
    assert!(RETIRE_BATCH.with(|batch| batch.borrow().0.is_empty()));
    // A thread that batched already (the translators) is as it was.
    super::retire_batching_here();
    drop(super::retire_scope());
    assert!(batching());
    RETIRE_HERE.with(|here| here.set(false));
    // They are dropped with the line, once each.
    for queue in &RETIRED {
        queue.lock().unwrap_or_else(|e| e.into_inner()).retain(|(at, kept)| !is_ours(*at, kept));
    }
    assert_eq!((in_line(), DROPPED.load(Ordering::SeqCst)), (0, 6));
}

/// What a thread pays to retire 100,000 objects: a push into the shared line under its one lock each, or a batch of 32
/// (an ignored test, the `bench_list2` input of the CI), on one thread and on four.
#[test]
#[ignore = "benchmark (build.yml bench_list2)"]
fn list2_bench_retire() {
    use super::{RetireBatch, Retired};
    use std::collections::VecDeque;
    use std::sync::Mutex;
    for threads in [1usize, 4] {
        let mut best = [f64::MAX; 2];
        for _ in 0..7 {
            for way in 0..2 {
                let line: Mutex<VecDeque<(u64, Retired)>> = Mutex::new(VecDeque::new());
                let t = std::time::Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..threads {
                        let line = &line;
                        sc.spawn(move || {
                            let mut batch = RetireBatch(Vec::new());
                            for n in 0..100_000u64 {
                                let item = (n / 1000, Retired::Any(Box::new(n)));
                                if way == 0 {
                                    line.lock().unwrap().push_back(item);
                                } else {
                                    batch.0.push(item);
                                    if batch.0.len() >= 32 {
                                        batch.flush_into(&mut line.lock().unwrap());
                                    }
                                }
                            }
                            batch.flush_into(&mut line.lock().unwrap());
                        });
                    }
                });
                best[way] = best[way].min(t.elapsed().as_secs_f64() * 1e9 / (threads * 100_000) as f64);
                assert_eq!(line.lock().unwrap().len(), threads * 100_000);
            }
        }
        println!("list2_bench_retire: {threads} thread(s), ns an object: one lock each {:.1}, batches of 32 {:.1}", best[0], best[1]);
    }
}

/// A list's batches take places in order, each its own; the first batch of a recording in a buffer finds the
/// buffer common and the later ones as the batch before left it; and after the recording the same places come
/// again from the first (the list keeps them from recording to recording). Whether the buffers are the list's own
/// (the default) or shared (`VICTORY_SCRATCH_SHARE=1`), and whatever their size (`VICTORY_BATCH_FIT`).
#[test]
fn a_lists_batches_take_places_in_order_and_come_back_after_a_recording() {
    let Some(host) = host() else {
        return;
    };
    let Ok(list) = host.new_list() else {
        return;
    };
    let slot = u64::from(crate::indirect::batch::JOBS * crate::indirect::batch::SLOT);
    let count = 2 * batches_per_buffer() as usize + 1;
    let mut taken: Vec<(*mut std::ffi::c_void, u32)> = Vec::new();
    for i in 0..count {
        let Some((buffer, at, state)) = list.batch_place() else {
            return;
        };
        assert_eq!(u64::from(at) % slot, 0, "a place starts on a batch");
        // SAFETY: a live buffer.
        assert!(u64::from(at) + slot <= unsafe { buffer.GetDesc() }.Width, "a place lies inside its buffer");
        let raw = buffer.as_raw();
        assert!(!taken.contains(&(raw, at)), "batch {i} has a place of its own");
        let fresh = !taken.iter().any(|t| t.0 == raw);
        assert_eq!(
            state,
            if fresh { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT },
            "batch {i}"
        );
        taken.push((raw, at));
    }
    // The recording closes (the buffers go back to common) and the next one begins again from the first place.
    list.close();
    list.reset();
    let Some((buffer, at, state)) = list.batch_place() else {
        return;
    };
    assert_eq!((buffer.as_raw(), at), taken[0]);
    assert_eq!(state, D3D12_RESOURCE_STATE_COMMON);
}

/// REVIEW52: a packed batch that got no job takes no bytes, and the batch after it is at the same offset in a buffer the
/// first one's pass left as indirect arguments, so it is not found common.
#[test]
fn a_packed_batch_after_one_with_no_job_finds_the_buffer_as_the_first_ones_pass_left_it() {
    let Some(host) = host() else {
        return;
    };
    let Ok(list) = host.new_list() else {
        return;
    };
    let Some((first, at, state)) = list.batch_place_in(Some(true)) else {
        return;
    };
    assert_eq!((at, state), (0, D3D12_RESOURCE_STATE_COMMON));
    // (No job was counted for it.)
    let (second, at, state) = list.batch_place_in(None).unwrap();
    assert_eq!((second.as_raw(), at), (first.as_raw(), 0));
    assert_eq!(state, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    list.close();
    list.reset();
}

/// `VICTORY_TRIM_PLACES`: the batches of a recording are packed in the list's own buffers, each after the jobs of the one
/// before it; the first batch of a buffer finds it common and the later ones as the batch before left it; a batch that
/// might not fit goes to the next buffer; and after the recording the same places come again from the first.
#[test]
fn packed_batches_follow_their_jobs_and_come_back_after_a_recording() {
    use crate::indirect::batch::{JOBS, SLOT};
    use std::sync::atomic::Ordering;
    let Some(host) = host() else {
        return;
    };
    let Ok(list) = host.new_list() else {
        return;
    };
    let slot = u64::from(SLOT);
    let Some((first, at, state)) = list.batch_place_in(Some(true)) else {
        return;
    };
    assert_eq!((at, state), (0, D3D12_RESOURCE_STATE_COMMON));
    // SAFETY: a live buffer.
    assert_eq!(unsafe { first.GetDesc() }.Width, super::trim::BUFFER_BYTES);
    let jobs = list.batch_counter().expect("a packed recording counts its jobs");
    jobs.store(3, Ordering::Relaxed);
    let (buffer, at, state) = list.batch_place_in(None).unwrap();
    assert_eq!(buffer.as_raw(), first.as_raw(), "the second batch lies in the same buffer, after the three jobs");
    assert_eq!(u64::from(at), 3 * slot);
    assert_eq!(state, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    // Full batches fill the buffer: three of them after the first two end it, and the next is in a buffer of its own,
    // common.
    let mut seen = vec![(buffer.as_raw(), at)];
    let mut next = (buffer.as_raw(), at);
    for _ in 0..8 {
        jobs.store(JOBS, Ordering::Relaxed);
        let (b, at, state) = list.batch_place_in(None).unwrap();
        assert!(u64::from(at) + u64::from(JOBS) * slot <= super::trim::BUFFER_BYTES, "room for every job a batch can hold");
        assert!(!seen.contains(&(b.as_raw(), at)), "a place of its own");
        let fresh = b.as_raw() != next.0;
        assert_eq!(
            state,
            if fresh { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT },
            "a buffer's first batch finds it common"
        );
        assert_eq!(fresh, at == 0);
        seen.push((b.as_raw(), at));
        next = (b.as_raw(), at);
    }
    assert!(seen.iter().any(|s| s.0 != first.as_raw()), "the buffer filled and the next one was made");
    // The recording closes (the buffers go back to common) and the next one begins at the first buffer's start.
    list.close();
    list.reset();
    let (buffer, at, state) = list.batch_place_in(Some(true)).unwrap();
    assert_eq!((buffer.as_raw(), at, state), (first.as_raw(), 0, D3D12_RESOURCE_STATE_COMMON));
    assert!(list.batch_counter().is_some());
    // A recording the other way lets the packed buffers go, and a list that is not packing has no counter.
    list.close();
    list.reset();
    let (_, at, _) = list.batch_place_in(Some(false)).unwrap();
    assert_eq!(at, 0);
    assert!(list.batch_counter().is_none());
}

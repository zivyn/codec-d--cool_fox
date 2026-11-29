//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Constants read on the card directly from a placed copy's host copy.
pub(super) static CONSTANTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether constant buffers reading bytes written earlier in the same list by
/// [`HostList::place_copy`] are snapshotted on the GPU (`VICTORY_PLACED_CONSTANTS=1`; off unless set: not yet measured
/// here; live in the A/B: each constant is read one way or the other, whatever the switch was for the one before).
fn placed_constants() -> bool {
    on() && crate::ab::live_flag!("VICTORY_PLACED_CONSTANTS")
}

/// Whether a constant that placed copies touch without the most recent covering all of it is also read in place
/// (`VICTORY_PLACED_PARTIAL=1`; off unless set: not yet measured; live in the A/B, and only with
/// [`placed_constants`]): the card snapshots it from the destination's host copy at its place in the list, which holds
/// what the copies wrote and, after a refresh of the whole range, the title's bytes where none did. Off, such a
/// constant is a fill of upload memory and a submission with one behind a flight is refused for it
/// (`card_steps::BEHIND_PLACED`: 8 to 20 ms a frame of the lane's wait in the world, run G35-1).
fn placed_partial() -> bool {
    crate::ab::live_flag!("VICTORY_PLACED_PARTIAL")
}

/// Since the last frame-rate line: constants read in place whole, constants read in place that the placed copies
/// covered in part ([`placed_partial`]), constants touched by copies through more than one host copy (left to fills),
/// and, with [`placed_constants`] off (diagnostics builds), those a fill read that placed copies touched, which are
/// the ones that refuse a submission behind flights: whole, partial, split.
pub(super) static COVERS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// How the copies placed so far in a recording lie over a constant `[src, end)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Cover {
    /// No placed copy touches it: a fill reads title memory as it is.
    Clear,
    /// The most recent placed copy that touches it covers all of it (its place in the list of copies).
    Whole(usize),
    /// Placed copies, all through one host copy, touch it and the most recent does not cover all of it (the place of
    /// the most recent).
    Partial(usize),
    /// Placed copies through more than one host copy touch it.
    Split,
}

/// [`Cover`] of `[src, end)` by `placed`, the placed copies in the order they stand in the list, as (destination,
/// end, key of the destination's host copy).
pub(super) fn cover(placed: impl DoubleEndedIterator<Item = (usize, usize, usize)> + ExactSizeIterator, src: usize, end: usize) -> Cover {
    let mut touching = placed.enumerate().rev().filter(|(_, (a, b, _))| *b > src && *a < end);
    let Some((at, (a, b, key))) = touching.next() else {
        return Cover::Clear;
    };
    if a <= src && end <= b {
        return Cover::Whole(at);
    }
    if touching.all(|(_, (_, _, other))| other == key) { Cover::Partial(at) } else { Cover::Split }
}

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                touches(&ranges, at, at + len)
            }
            &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
            Step::Host(_, (from, to), _) => touches(&ranges, *from, *to),
            Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
            _ => false,
        })
    })
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    crate::host::ours::drain(crate::host::ours::Site::Place);
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// Whether the device orders buffer accesses with enhanced barriers (the one kind of barrier
/// [`copy_ordered`] uses).
pub(crate) fn enhanced_barriers(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Copies `len` bytes of `src` at `src_at` to `dst` at `dst_at` at this place of an open `list`, after
/// everything the list recorded before and before everything it records next (a barrier on all of the
/// device's work on both sides), for the move of a page of an arena between its tiers
/// (`crate::bvhres`). `false`, with nothing recorded, if the device has no enhanced barriers or the
/// list cannot take them.
///
/// # Safety
/// An open list; live buffers (the caller keeps them until the list has run), ranges inside them.
pub(crate) unsafe fn copy_ordered(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    dst_at: u64,
    src: &ID3D12Resource,
    src_at: u64,
    len: u64,
) -> bool {
    if !enhanced_barriers(host) {
        return false;
    }
    let Ok(l7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    let all = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }];
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: all.as_ptr() },
    }];
    crate::host::ours::drain(crate::host::ours::Site::Place);
    // SAFETY: the caller's; the barrier groups live through the calls.
    unsafe {
        l7.Barrier(&group);
        list.CopyBufferRegion(dst, dst_at, src, src_at, len);
        l7.Barrier(&group);
    }
    true
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.placed_written.push((dst, dst + len, to.clone()));
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        self.has_placed.store(true, Ordering::Relaxed);
        self.changed(super::gens::Cause::PlaceCopy);
        true
    }

    /// Snapshots `[src, src + len)` on the card when the most recent write to
    /// those bytes in this recording is a [`HostList::place_copy`] that
    /// covers the whole range, returning `(buffer, gpu_address)` in
    /// `D3D12_RESOURCE_STATE_GENERIC_READ`.
    pub(crate) fn place_constant(&self, src: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        if len == 0 || !self.has_placed.load(Ordering::Relaxed) {
            return None;
        }
        if !placed_constants() {
            #[cfg(feature = "diagnostics")]
            self.count_cover_left_to_fills(src, len);
            return None;
        }
        let end = src.checked_add(len)?;
        let host = host()?;
        let alloc = (len as u64).next_multiple_of(256);
        let partial = placed_partial();
        let (from, mut cbv_slot, whole) = {
            let mut deferred = self.deferred();
            let keys = deferred.placed_written.iter().map(|(a, b, shadow)| (*a, *b, std::sync::Arc::as_ptr(shadow) as usize));
            let (at, whole) = match cover(keys, src, end) {
                Cover::Clear => return None,
                Cover::Whole(at) => (at, true),
                Cover::Partial(at) if partial => (at, false),
                Cover::Partial(_) => return None,
                Cover::Split => {
                    COVERS[2].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            };
            let shadow = &deferred.placed_written[at].2;
            let (start, shadow_len) = shadow.span();
            if shadow.in_place() || (src as u64) < start || (end as u64) > start + shadow_len {
                return None;
            }
            let from = shadow.clone();
            let slot = match deferred.placed_cbv.as_mut() {
                Some((buf, cap, used)) if *used + alloc <= *cap => {
                    let at = *used;
                    *used += alloc;
                    Some((buf.clone(), at, true))
                }
                _ => None,
            };
            (from, slot, whole)
        };
        if !whole {
            // The bytes no placed copy wrote are the title's, as a fill would have read them at submission: brought into
            // the host copy before the list runs (the copies then write theirs over them, in the order of the list).
            from.refresh(self, src as u64, len as u64);
            COVERS[1].fetch_add(1, Ordering::Relaxed);
        } else {
            COVERS[0].fetch_add(1, Ordering::Relaxed);
        }
        if cbv_slot.is_none() {
            let cap = alloc.max(64 << 10);
            let buf = host.uav_buffer(cap)?;
            name(&buf, || "placed constants on the card".into());
            let old = {
                let mut deferred = self.deferred();
                match deferred.placed_cbv.as_mut() {
                    Some((existing, existing_cap, used)) if *used + alloc <= *existing_cap => {
                        let at = *used;
                        *used += alloc;
                        cbv_slot = Some((existing.clone(), at, true));
                        None
                    }
                    _ => {
                        cbv_slot = Some((buf.clone(), 0, false));
                        deferred.placed_cbv.replace((buf, cap, alloc)).map(|(b, _, _)| b)
                    }
                }
            };
            if let Some(old) = old {
                self.keep(&old);
            }
        }
        let (cbv_buf, at, was_used) = cbv_slot?;
        // SAFETY: `self.list` is open; `cbv_buf` is kept alive in `Deferred`
        // until reset, `from` is a live host copy covering `[src, end)`, and
        // `at..at + len` fits in `cbv_buf`.
        unsafe {
            if was_used {
                self.list.ResourceBarrier(&[transition(
                    &cbv_buf,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&cbv_buf, at, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(
                &cbv_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )]);
            let gpu = cbv_buf.GetGPUVirtualAddress() + at;
            CONSTANTS.fetch_add(1, Ordering::Relaxed);
            Some((cbv_buf, gpu))
        }
    }

    /// With [`placed_constants`] off: counts a constant that a fill is made for although placed copies touch it
    /// (diagnostics builds): those are the fills that refuse a submission behind flights.
    #[cfg(feature = "diagnostics")]
    fn count_cover_left_to_fills(&self, src: usize, len: usize) {
        let Some(end) = src.checked_add(len) else {
            return;
        };
        let deferred = self.deferred();
        let keys = deferred.placed_written.iter().map(|(a, b, shadow)| (*a, *b, std::sync::Arc::as_ptr(shadow) as usize));
        match cover(keys, src, end) {
            Cover::Clear => {}
            Cover::Whole(_) => {
                COVERS[3].fetch_add(1, Ordering::Relaxed);
            }
            Cover::Partial(_) => {
                COVERS[4].fetch_add(1, Ordering::Relaxed);
            }
            Cover::Split => {
                COVERS[5].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::{Cover, cover};

    fn covered(placed: &[(usize, usize, usize)], src: usize, end: usize) -> Cover {
        cover(placed.iter().copied(), src, end)
    }

    #[test]
    fn a_constant_no_placed_copy_touches_is_clear() {
        assert_eq!(covered(&[], 100, 200), Cover::Clear);
        // (Ranges that only meet at an end do not touch.)
        let placed = [(0, 100, 1), (200, 300, 1)];
        assert_eq!(covered(&placed, 100, 200), Cover::Clear);
        assert_eq!(covered(&placed, 300, 400), Cover::Clear);
        assert_eq!(covered(&placed, 0, 0), Cover::Clear);
    }

    #[test]
    fn the_most_recent_copy_over_a_constant_decides_whether_it_is_whole() {
        // One that covers it, exactly or with room.
        assert_eq!(covered(&[(100, 200, 1)], 100, 200), Cover::Whole(0));
        assert_eq!(covered(&[(0, 500, 1)], 100, 200), Cover::Whole(0));
        // Two over it: the later one is the one that counts, whichever way round.
        assert_eq!(covered(&[(150, 160, 1), (0, 500, 1)], 100, 200), Cover::Whole(1));
        assert_eq!(covered(&[(0, 500, 1), (150, 160, 1)], 100, 200), Cover::Partial(1));
        // Copies that do not touch it are not looked at at all.
        assert_eq!(covered(&[(0, 500, 1), (700, 800, 2)], 100, 200), Cover::Whole(0));
    }

    #[test]
    fn copies_through_one_host_copy_that_cover_a_constant_in_parts_are_partial() {
        // Two that abut, the constant across them: the later covers only its part.
        let placed = [(0, 100, 7), (100, 200, 7)];
        assert_eq!(covered(&placed, 50, 150), Cover::Partial(1));
        // Over one end of it, with bytes left that none wrote.
        assert_eq!(covered(&[(0, 120, 7)], 100, 200), Cover::Partial(0));
        assert_eq!(covered(&[(150, 400, 7)], 100, 200), Cover::Partial(0));
        // In the middle of it.
        assert_eq!(covered(&[(120, 140, 7)], 100, 200), Cover::Partial(0));
    }

    #[test]
    fn copies_through_more_than_one_host_copy_over_a_constant_are_split() {
        let placed = [(0, 100, 7), (100, 200, 8)];
        assert_eq!(covered(&placed, 50, 150), Cover::Split);
        // A copy through another host copy that does not touch it changes nothing.
        let placed = [(0, 100, 7), (100, 150, 8), (300, 400, 9)];
        assert_eq!(covered(&placed, 50, 90), Cover::Whole(0));
        assert_eq!(covered(&placed, 120, 160), Cover::Partial(1));
    }

    /// The move of a page between the tiers of an arena (`crate::bvhres`): `copy_ordered` puts the bytes of a
    /// range of one buffer into another at its place in a list, after what the list recorded before (a copy
    /// into the source) and before what it records next (a copy out of the destination), or records nothing and
    /// says so on a device that has no enhanced barriers. A page of 64 KiB, the bytes made by a pattern, a
    /// neighbour range of the destination left as it was.
    #[test]
    fn a_page_is_copied_between_buffers_in_place_or_refused_for_want_of_enhanced_barriers() {
        use super::*;
        let Some(host) = super::host() else {
            return;
        };
        const LEN: usize = 3 << 16;
        const PAGE: usize = 1 << 16;
        let Some((allocator, list)) = host.make_prelude() else {
            return;
        };
        let (Some(source), Some(dest)) = (host.uav_buffer(LEN as u64), host.uav_buffer(LEN as u64)) else {
            return;
        };
        let (Some((upload, up)), Some((out, back))) = (host.upload_buffer(LEN as u64), host.shared_buffer(LEN as u64)) else {
            return;
        };
        let pattern = |i: usize| (i.wrapping_mul(2654435761) >> 7) as u8;
        // SAFETY: the mapping of an upload buffer of LEN bytes.
        unsafe { (0..LEN).for_each(|i| up.add(i).write(pattern(i))) };
        let enhanced = super::enhanced_barriers(host);
        let mut recorded = false;
        // SAFETY: objects of our own, waited for before they go; an open list and live buffers.
        unsafe {
            allocator.Reset().unwrap();
            list.Reset(&allocator, None).unwrap();
            list.CopyBufferRegion(&source, 0, &upload, 0, LEN as u64);
            // The second page of the source goes to the first page of the destination.
            recorded = super::copy_ordered(host, &list, &dest, 0, &source, PAGE as u64, PAGE as u64);
            if recorded {
                list.CopyBufferRegion(&out, 0, &dest, 0, LEN as u64);
            }
            list.Close().unwrap();
            if recorded {
                let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                host.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                host.queue.Signal(&fence, 1).unwrap();
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, INFINITE);
                let _ = windows::Win32::Foundation::CloseHandle(event);
                // The first page of the destination holds the source's second page; the rest was not touched.
                for i in 0..PAGE {
                    assert_eq!(back.add(i).read(), pattern(PAGE + i), "byte {i} of the moved page");
                }
            }
        }
        assert_eq!(recorded, enhanced, "recorded exactly where the device has enhanced barriers");
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }

    /// On the card only (`--ignored`): a constant read in place holds the bytes the placed copy wrote.
    #[test]
    #[ignore = "needs the card"]
    fn place_constant_reads_what_place_copy_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let Some(host) = super::host() else {
            return;
        };
        const LEN: usize = 64 << 10;
        // SAFETY: fresh 64 KiB page-aligned allocation for the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(base != 0);
        // Initialize source bytes outside the destination range.
        let src = base + 4096;
        let dst = base + 8192;
        // SAFETY: `base..base + LEN` is committed read-write memory.
        unsafe {
            for i in 0..512 {
                ((src + i) as *mut u8).write((i.wrapping_mul(37) ^ 0xa5) as u8);
            }
        }
        crate::shadow::register(0x501a_ce01, base as u64, LEN as u64, false);
        let _shadow = crate::shadow::find(dst as u64, 512).expect("shadow for registered range");
        let list = host.new_list().unwrap();
        assert!(list.place_copy(dst, src, 512));
        // Partial overlap or disjoint ranges must bail out cleanly.
        assert!(list.place_constant(dst - 16, 64).is_none());
        assert!(list.place_constant(dst + 480, 64).is_none());
        assert!(list.place_constant(base + 16384, 64).is_none());
        let (buf1, gpu1) = list.place_constant(dst, 256).expect("first slice inside placed copy");
        let (buf2, gpu2) = list.place_constant(dst + 256, 256).expect("second slice inside placed copy");
        assert_eq!(gpu1 % 256, 0);
        assert_eq!(gpu2 % 256, 0);
        assert!(!list.deferred().copies.iter().any(|s| matches!(s, super::Step::Fill(..))));

        let (out, out_ptr) = host.shared_buffer(512).unwrap();
        // SAFETY: `list` is open; offsets match `gpu1`/`gpu2` inside `buf1`/`buf2`.
        unsafe {
            let off1 = gpu1 - buf1.GetGPUVirtualAddress();
            let off2 = gpu2 - buf2.GetGPUVirtualAddress();
            list.list.CopyBufferRegion(&out, 0, &buf1, off1, 256);
            list.list.CopyBufferRegion(&out, 256, &buf2, off2, 256);
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        // SAFETY: `out_ptr` is a 512-byte shared buffer mapping, and `src` is inside `base..base + LEN`.
        let got = unsafe { std::slice::from_raw_parts(out_ptr, 512) };
        let expected = unsafe { std::slice::from_raw_parts(src as *const u8, 512) };
        assert_eq!(got, expected);
        crate::shadow::unregister(0x501a_ce01, base as u64);
        // SAFETY: `base` was allocated with `VirtualAlloc` and `list` has finished.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }
}

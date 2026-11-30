//! The host descriptors already made for the title's shader views of textures (`VICTORY_DESC_CACHE=1`; DESC1).
//!
//! A host slot made for a view of a texture object costs the driver's `CreateShaderResourceView` into a staging slot and
//! a copy of that into the heap, for each slot the title writes the view into, and the title writes the same view
//! (the same entry of the table of views, [`super::View`]) into many slots, again and again: it builds the descriptors
//! of a draw's textures out of a heap it keeps for the purpose. Here each descriptor that was made for a record stays in
//! a heap of the CPU's (not shader visible, the one kind of heap a descriptor is copied from), and a slot that is to be
//! made from the same record is the copy of that: one `CopyDescriptorsSimple` in place of the creation and the copy of
//! the staged one.
//!
//! What a cached descriptor stands for: the record names a view of the table of views by its entry and the entry's
//! generation, and a view of that generation is one view for good (a freed entry has another generation when it is
//! used again, [`super::forget`]). What the host makes of the view depends on the host copy of the texture it
//! names and on the first level it shows, which is all the entry says besides the record: the copy by its serial (a
//! host copy made in place of another has another one), the level for a texture made level by level. A cached
//! descriptor is used only for the serial and the first level the texture has now, and the copy the slot keeps is
//! the one the title's resource has now, so a texture made again, grown or shown from another level is made as before
//! (and the entry is replaced).
//!
//! A direct-mapped table of [`ENTRIES`] descriptors by a hash of the record; each entry has a lock of its own, held for
//! the copy in or out (the copy reads or writes the entry's descriptor, so nobody may replace it meanwhile).

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::host;

/// Descriptors the cache holds (a power of two).
const ENTRIES: usize = 1 << 16;

/// What an entry's descriptor was made for. A key of 0: empty (a record's key is never 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Meta {
    key: u64,
    serial: u64,
    /// The first level the view was made to show; `u32::MAX`: not a texture made level by level.
    first: u32,
}

pub(crate) struct Cache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    entries: Box<[Mutex<Meta>]>,
}

// SAFETY: descriptor heaps are free-threaded; an entry's descriptor is written and read only under its lock.
unsafe impl Send for Cache {}
// SAFETY: as above.
unsafe impl Sync for Cache {}

/// Whether the cache is used (`VICTORY_DESC_CACHE=1`; live in an A/B).
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_DESC_CACHE")
}

/// The cache, made on first use (`None`: the device would not make the heap).
pub(crate) fn get() -> Option<&'static Cache> {
    static CACHE: std::sync::OnceLock<Option<Cache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(Cache::new).as_ref()
}

impl Cache {
    fn new() -> Option<Cache> {
        let host = host()?;
        // SAFETY: plain heap creation, of the kind the staging slots are (CPU only).
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: ENTRIES as u32,
                ..Default::default()
            })
        }
        .inspect_err(|e| tracing::warn!(error = %e, "no heap for the cache of made descriptors"))
        .ok()?;
        // SAFETY: a live heap, plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        let entries = (0..ENTRIES).map(|_| Mutex::new(Meta::default())).collect();
        Some(Cache { _heap: heap, start, step, entries })
    }

    fn entry(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize % ENTRIES
    }

    fn at(&self, entry: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + entry * self.step }
    }

    /// Runs `copy` with the descriptor made for record `key` at texture copy `serial` and first level `first`, if the
    /// cache has it, and says whether it had it. `copy` is under the entry's lock: it must be the copy of the descriptor
    /// (it is given the CPU handle to copy from), nothing that waits.
    pub(crate) fn take(
        &self,
        key: u64,
        serial: u64,
        first: u32,
        copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    ) -> bool {
        let entry = Self::entry(key);
        let meta = self.entries[entry].lock().unwrap_or_else(|e| e.into_inner());
        if *meta != (Meta { key, serial, first }) {
            return false;
        }
        copy(self.at(entry));
        true
    }

    /// Keeps the descriptor at `from` (a CPU-only heap's slot, just made for the record) as the one for `key`, `serial`
    /// and `first`, in place of what the entry held.
    pub(crate) fn put(&self, key: u64, serial: u64, first: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let Some(host) = host() else { return };
        let entry = Self::entry(key);
        let mut meta = self.entries[entry].lock().unwrap_or_else(|e| e.into_inner());
        // The entry is not the cache's until the copy is done.
        *meta = Meta::default();
        // SAFETY: slots of two CPU-only heaps of ours; the entry's lock is held.
        unsafe {
            host.device.CopyDescriptorsSimple(1, self.at(entry), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };
        *meta = Meta { key, serial, first };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_has_one_entry_and_the_entries_are_spread() {
        assert_eq!(Cache::entry(0x1234_5678_9abc), Cache::entry(0x1234_5678_9abc));
        let mut seen = std::collections::HashSet::new();
        for i in 1..4096u64 {
            let key = (7u64 << 32) | i;
            assert!(Cache::entry(key) < ENTRIES);
            seen.insert(Cache::entry(key));
        }
        // 4,095 consecutive records of one generation land in at least 3,500 entries of 65,536.
        assert!(seen.len() > 3_500, "{}", seen.len());
    }

    #[test]
    fn what_an_entry_stands_for_is_the_record_the_copy_and_the_level() {
        let a = Meta { key: 5, serial: 1, first: u32::MAX };
        assert_eq!(a, Meta { key: 5, serial: 1, first: u32::MAX });
        assert_ne!(a, Meta { key: 5, serial: 2, first: u32::MAX });
        assert_ne!(a, Meta { key: 5, serial: 1, first: 3 });
        assert_ne!(a, Meta { key: 6, serial: 1, first: u32::MAX });
        // The empty entry stands for no record: a record's key is never 0 (generations start at 1).
        assert_ne!(Meta::default(), Meta { key: 1, serial: 0, first: 0 });
    }

    /// With a device: a descriptor put in is copied out only for what it was made for. (Needs an adapter; WARP in CI.)
    #[test]
    fn a_descriptor_comes_out_only_for_the_record_copy_and_level_it_went_in_for() {
        let Some(cache) = get() else { return };
        let Some(host) = host() else { return };
        let (key, serial) = (0xfeed_0000_0000_0001u64, 9u64);
        // Any CPU-only slot to copy from: the cache's last entry stands in for a staged one (a null view in it).
        let last = ENTRIES - 1;
        if Cache::entry(key) == last {
            return;
        }
        let from = cache.at(last);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        // SAFETY: a slot of the cache's own heap; a null resource is allowed with a description.
        unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), from) };
        cache.put(key, serial, u32::MAX, from);
        let mut copies = 0;
        assert!(cache.take(key, serial, u32::MAX, |_| copies += 1));
        assert!(!cache.take(key, serial + 1, u32::MAX, |_| copies += 1));
        assert!(!cache.take(key, serial, 2, |_| copies += 1));
        assert!(!cache.take(key ^ 1, serial, u32::MAX, |_| copies += 1));
        assert_eq!(copies, 1);
    }
}

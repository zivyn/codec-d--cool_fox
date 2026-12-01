//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
mod eventlog;
#[cfg(windows)]
mod background;
#[cfg(windows)]
mod bake_chunks;
#[cfg(windows)]
mod bake_par;
#[cfg(windows)]
mod bake_pre;
#[cfg(windows)]
mod bake_shards;
#[cfg(windows)]
mod lux;
#[cfg(windows)]
mod exposure;
#[cfg(windows)]
mod bufscan;
mod asked;
mod changes;
pub mod defaults;
mod degrade;
mod room;
mod relief;
pub mod lockstat;
#[cfg(windows)]
mod claims;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(all(windows, feature = "diagnostics"))]
mod probe_watch;
#[cfg(all(windows, feature = "diagnostics"))]
mod shadowdump;
#[cfg(any(test, all(windows, feature = "diagnostics")))]
mod capture_window;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(windows)]
pub mod commit;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
#[cfg(windows)]
mod lane14;
mod lane7;
#[cfg(all(windows, any(test, feature = "diagnostics")))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod parks;
#[cfg(all(windows, any(test, feature = "diagnostics")))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod lanestall;
mod stallmark;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod geom;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod land;
#[cfg(windows)]
mod lean;
pub mod list;
pub mod object;
#[cfg_attr(not(windows), allow(dead_code))]
mod occlusion;
pub mod pipeline;
mod precompiled;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod wide;
#[cfg(windows)]
mod pool;
mod reaper;
#[cfg(windows)]
mod ram;
pub mod rescue;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
#[cfg(windows)]
mod barrier;
mod precise;
#[cfg(windows)]
mod lazy_wait;
#[cfg_attr(not(windows), allow(dead_code))]
mod lowbudget;
#[cfg(windows)]
mod priority;
#[cfg(windows)]
mod lodfeed;
#[cfg(windows)]
mod vram;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod rawread;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod sizes;
#[cfg(windows)]
pub mod bvhcalls;
#[cfg(windows)]
mod geoready;
#[cfg(windows)]
mod bvhres;
#[cfg(windows)]
mod pagedrive;
#[cfg(windows)]
mod dirtylane;
#[cfg(windows)]
mod cardahead;
#[cfg(windows)]
mod prefault;
#[cfg(windows)]
mod prefill;
#[cfg(windows)]
mod refresh1;
#[cfg(windows)]
mod refresh3;
#[cfg(windows)]
mod refresh4;
#[cfg(windows)]
mod rpool1;
#[cfg(windows)]
mod placedcache;
#[cfg(windows)]
mod propcount;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod standin;
#[cfg(windows)]
mod sites;
#[cfg(windows)]
mod owners;
#[cfg(windows)]
mod tiles;
#[cfg(windows)]
mod tilebatch;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
mod heat;
#[cfg(windows)]
mod placeauto;
#[cfg(windows)]
mod hotkeys;
#[cfg(windows)]
mod pace;
mod switch;
pub use switch::on as env_on;
#[cfg(windows)]
pub mod ab;
mod opcost;
#[cfg(windows)]
mod texpace;
mod texprio;
#[cfg(windows)]
mod roomprio;
mod viewat;
#[cfg(windows)]
mod echo;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod screenshot;
pub mod timeline;
#[cfg(windows)]
pub mod syncshim;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
pub mod titlecpu;
#[cfg(windows)]
mod titlestat;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod threadcpu;
#[cfg(windows)]
mod idlelog;
#[cfg(windows)]
mod stuck;
#[cfg(windows)]
mod tilecap;
#[cfg(windows)]
mod sched;
#[cfg(windows)]
mod place;
#[cfg(windows)]
mod placefirst;
#[cfg(windows)]
mod reserve;
#[cfg(windows)]
mod crit;
#[cfg(windows)]
mod drvcall;
#[cfg(windows)]
mod nullhost;
#[cfg(windows)]
mod pagetrap;
#[cfg(windows)]
mod readcensus;
#[cfg(windows)]
mod readprobe;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texwatch;
#[cfg(windows)]
mod mosaic;
#[cfg(windows)]
mod mosaic4;
#[cfg(windows)]
mod tilerest;

#[cfg(windows)]
pub use host::on_failure;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// Whether `VICTORY_WAIT_NICE` is on now (`VICTORY_AB` may flip it while the title runs): the loader asks, at each pass of
/// a wait loop of the title's (`victory_loader::wait_nice_from`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn wait_nice_now() -> bool {
    ab::live_flag!("VICTORY_WAIT_NICE")
}

/// Whether `VICTORY_WAIT_ADDR` is on now (`VICTORY_AB` may flip it while the title runs): the loader asks at each pass
/// of a wait loop of the title's (`victory_loader::wait_addr_from`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn wait_addr_now() -> bool {
    ab::live_flag!("VICTORY_WAIT_ADDR")
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
/// For the tests of the runtime's hooks (`kernel_will_read`): traps the page at `at` hard, as a landing of
/// `VICTORY_GPUPAGES=shadow` does, so that the kernel's read of it fails until the hook has let it go. Whether it
/// was trapped (a private read-write page). Not for the game.
#[cfg(windows)]
#[doc(hidden)]
pub fn gpupages_trap_for_test(at: usize) -> bool {
    watch::install();
    pagetrap::arm_for_test(at & !4095)
}

/// Whether the page at `at` is trapped (`gpupages_trap_for_test`) now.
#[cfg(windows)]
#[doc(hidden)]
pub fn gpupages_trapped_for_test(at: usize) -> bool {
    pagetrap::trapped(at)
}
#[cfg(windows)]
pub mod addrset;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view, title_memory_views};
#[cfg(windows)]
pub use shadow::{title_memory_gpu_readonly, title_memory_gpu_writable};
#[cfg(windows)]
pub use watch::mapping_stats;
#[cfg(windows)]
pub use watch::{
    Frozen, PrivateBacker, Remapping, freeze_others, set_private_backer, set_unmap_finisher, title_memory_asked, title_memory_parts, title_memory_private, title_memory_unprivate, kernel_writing, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_reading_beside_now_of, title_memory_reading_now_of,
    title_memory_land_first, title_memory_land_first_wanted, title_memory_reading_of, title_memory_remapped, title_memory_remapping, title_memory_remapping_of, title_memory_striped,
    title_memory_splitting, title_memory_unmapping, title_memory_unpin_wait, title_memory_written,
    will_read as kernel_will_read, writing as kernel_will_write,
};

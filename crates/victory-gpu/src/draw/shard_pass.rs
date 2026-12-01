//! The sharded pass of a decoration bake (`VICTORY_BAKE_SHARDS=<n>`, off; the engine, the planner and the tests are in
//! [`crate::bake_shards`]).
//!
//! `State::heap_textures_pass` hands the slots it found due to [`State::texture_slots_sharded`] instead of the serial loop
//! when the bake has a chunk ring (`VICTORY_BAKE_CHUNK`) and the switch is on. The slots go by ROUNDS of about one chunk of
//! bytes; each round is split in at most `n` shards, all the slots of one texture in one shard and in the pass's order; the
//! shards run the very loop of the serial pass ([`State::texture_slots_loop`]: the same checks, the same budgets, the same
//! queue bookkeeping per slot), each on its own thread into a list of its own; the pass thread seals the lists as chunks in
//! shard order and takes the slots of the chunks whose fence has been waited for, as it does after any chunk. Nothing is
//! published by a shard, and nothing per texture.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{BakeSync, HostList, SPENT, SlotsCx, SlotsEnd, State, TESTED_DEPTH};
use crate::bake_shards::{self, Item};
use crate::descriptor::View;
use crate::resource::HostTexture;

/// What a shard hands back to the pass thread.
struct ShardOut {
    end: SlotsEnd,
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<Arc<HostTexture>>,
    bytes: u64,
}

/// The references a shard's job takes to the thread that runs it: the pass's settings, the heap and its host side (the
/// objects every translator thread uses at once), and the shard's own list.
struct Env<'a> {
    cx: SlotsCx<'a>,
    heap: &'a crate::descriptor::Heap,
    host: &'a crate::descriptor::host::HostHeap,
    list: *const HostList,
}

// SAFETY: `heap` and `host` are the heap and host side of the heap that every translator thread reads and writes through
// its own locks; `cx` holds plain values and references to sets the pass does not change while the round runs; `list` is
// the list of this shard alone (the chunker handed it out, and takes it back only after the round has ended): one thread
// records into it, and the thread that runs the shard is not the one that submits it.
unsafe impl Send for Env<'_> {}

/// A thread's flags the shard sets and puts back (also when it panics).
pub(super) struct Restore {
    baking: bool,
    depth: (usize, bool),
    /// The pick and the verdict of the levels a slot sets around its recording: a helper that runs a shard has none of its
    /// own to lose, and a shard that panics leaves none behind on it.
    picking: Option<u64>,
    pending: Option<crate::texture::levels::Pending>,
}

impl Restore {
    pub(super) fn set(baking: bool) -> Self {
        Restore {
            baking: crate::texture::BAKING.replace(baking),
            depth: TESTED_DEPTH.replace((0, false)),
            picking: crate::texture::PICKING.replace(None),
            pending: crate::texture::levels::replace_pending(None),
        }
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        crate::texture::BAKING.set(self.baking);
        TESTED_DEPTH.set(self.depth);
        crate::texture::PICKING.set(self.picking);
        crate::texture::levels::set_pending(self.pending.take());
    }
}

impl Env<'_> {
    /// One shard, on the thread that took it: the loop of the pass over `slots`, with the thread-locals the pass sets for
    /// its own thread (`BAKING`, the texture room of a bake) set on this one, and a `BakeSync` of its own.
    fn go(self, slots: Vec<(u32, u64)>) -> ShardOut {
        let _restore = Restore::set(self.cx.baking);
        let _room = self.cx.required.then(crate::resource::bake_room);
        let mut sync = BakeSync {
            publish: Vec::new(),
            keep: Vec::new(),
            ahead: Vec::new(),
            chunks: None,
            bytes: 0,
            shards: None,
        };
        // SAFETY: the shard's own list, valid until the pass thread seals it after the round (see `Env`).
        let list: &HostList = unsafe { &*self.list };
        // `VICTORY_BAKE_DETILE_PAR`: the staging buffers this shard's uploads defer for the submission are detiled here,
        // on this thread, when the shard has recorded them (the submission then only checks them, `crate::texture::pre`).
        let collecting =
            (crate::bake_pre::detile_par() > 0).then(crate::texture::pre::Collecting::begin);
        let end = State::texture_slots_loop(
            &self.cx,
            list,
            self.heap,
            self.host,
            Some(&mut sync),
            &slots,
            0,
        );
        if let Some(collecting) = collecting {
            let staged = collecting.take();
            crate::texture::pre::detile_here(&staged);
        }
        ShardOut {
            end,
            publish: sync.publish,
            keep: sync.keep,
            bytes: sync.bytes,
        }
    }
}

/// What the planner needs of the slot `index`: the texture its view makes (a hash of the address and the resource
/// description the host texture is keyed by) and the bytes of title memory it shows.
fn item_of(heap: &crate::descriptor::Heap, index: u32) -> Item {
    const BUFFER: u32 = 1;
    match heap.handle(index).and_then(crate::descriptor::view) {
        Some(View::Placed(false, resource, desc)) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let first = crate::resource::first_mip(&desc);
            let weight = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
            // (Words 1 and 13 of the description are the filler `resource::texture_at` leaves out of its key: left out
            // here too, so two views of one texture are one key.)
            let mut key = resource;
            key[1] = 0;
            key[13] = 0;
            let hash = key.iter().fold(address, |h, &w| {
                (h.rotate_left(9) ^ u64::from(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            });
            Item { key: hash, weight }
        }
        // A texture object the host or the title fills: the slots that show one object are one key.
        Some(View::Shader(object, _)) => Item {
            key: (object as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1 << 63,
            weight: 1,
        },
        // Anything else is cheap and has nothing in common with another slot.
        _ => Item {
            key: !u64::from(index) & !(1 << 63),
            weight: 0,
        },
    }
}

impl State {
    /// The loop of the texture pass of a bake with a chunk ring, in rounds of shards (see the module's text). Returns what
    /// the serial loop returns: whether every slot was served, where it stopped, and whether the device was gone.
    pub(super) fn texture_slots_sharded(
        cx: &SlotsCx<'_>,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
        due: &[(u32, u64)],
    ) -> SlotsEnd {
        let want = bake_shards::shards().clamp(1, bake_shards::MAX_SHARDS);
        let round_bytes = crate::bake_chunks::chunk_bytes().unwrap_or(192 << 20);
        let planning = Instant::now();
        let items: Vec<Item> = due.iter().map(|&(index, _)| item_of(heap, index)).collect();
        let mut stats = bake_shards::Stats {
            plan_us: planning.elapsed().as_micros() as u64,
            ..Default::default()
        };
        let mut end = SlotsEnd {
            served: true,
            at_now: due.len(),
            removed: false,
        };
        let Some(chunks) = sync.chunks.as_mut() else {
            return Self::texture_slots_loop(cx, list, heap, host, Some(sync), due, 0);
        };
        chunks.widen(want);
        // What the flush recorded (the open chunk, with its slots) goes to the card before every shard's list.
        let ready = chunks.rotate(&mut sync.publish, &mut sync.keep);
        let no_list = chunks.no_list();
        for (index, handle, key) in ready {
            let _ = host.publish_uploaded_slot(index, handle, key);
        }
        if no_list {
            // No list for the next chunk: the flush's list stayed open and would be sealed behind the shards' lists (an older
            // recording of a texture after a newer one). The whole pass goes through the serial loop, in the order it had.
            tracing::warn!(
                "no host list for the shards of a decoration bake: the pass goes in one (VICTORY_BAKE_SHARDS)"
            );
            return Self::texture_slots_loop(cx, list, heap, host, Some(sync), due, 0);
        }
        let mut pos = 0;
        while pos < due.len() {
            if cx.began.elapsed() > cx.span || SPENT.load(Ordering::Relaxed) >= cx.bytes_at_most {
                end.served = false;
                end.at_now = pos + 1;
                break;
            }
            let stop = bake_shards::round_end(&items, pos, round_bytes, bake_shards::ROUND_SLOTS);
            let mut parts = bake_shards::split(&items[pos..stop], want);
            let lists = chunks.take_shard_lists(parts.len());
            if lists.is_empty() {
                tracing::warn!(
                    "no host list for the shards of a decoration bake: the rest of the pass goes in one (VICTORY_BAKE_SHARDS)"
                );
                let rest = Self::texture_slots_loop(
                    cx,
                    list,
                    heap,
                    host,
                    Some(&mut *sync),
                    &due[pos..],
                    0,
                );
                end.served = rest.served;
                end.at_now = pos + rest.at_now;
                end.removed = rest.removed;
                break;
            }
            if lists.len() < parts.len() {
                parts = bake_shards::split(&items[pos..stop], lists.len());
            }
            let jobs: Vec<_> = parts
                .iter()
                .zip(lists.iter())
                .map(|(shard, shard_list)| {
                    let slots: Vec<(u32, u64)> = shard.iter().map(|&at| due[pos + at]).collect();
                    let env = Env {
                        cx: *cx,
                        heap,
                        host,
                        list: std::ptr::from_ref(&shard_list.0),
                    };
                    move || env.go(slots)
                })
                .collect();
            let began = Instant::now();
            let ran = bake_shards::run(jobs);
            stats.add(began.elapsed().as_micros() as u64, &ran);
            stats.slots += (stop - pos) as u64;
            // Every shard has finished: their lists are sealed in shard order, whichever thread ran which.
            let sealing = Instant::now();
            let mut panic = None;
            let mut served = true;
            // A shard that panicked: the pass fails, and nothing of this round is sealed (its lists are dropped unsent), so
            // no chunk of a failed round puts slots in the tracker that nobody will publish.
            let failed = ran.iter().any(|r| r.result.is_err());
            for (ran, shard_list) in ran.into_iter().zip(lists) {
                if failed {
                    if let Err(payload) = ran.result {
                        panic.get_or_insert(payload);
                    }
                    continue;
                }
                match ran.result {
                    Ok(out) => {
                        served &= out.end.served;
                        end.removed |= out.end.removed;
                        stats.bytes += out.bytes;
                        sync.bytes += out.bytes;
                        chunks.seal_shard(shard_list, out.bytes, ran.us, out.publish, out.keep);
                    }
                    Err(payload) => {
                        panic.get_or_insert(payload);
                    }
                }
            }
            if let Some(payload) = panic {
                // (A shard failed: the pass fails with its message, after the others have finished.)
                stats.seal_us += sealing.elapsed().as_micros() as u64;
                sync.shards = Some(stats);
                std::panic::resume_unwind(payload);
            }
            // The slots of the chunks that have landed are published now: their copies have run.
            for (index, handle, key) in chunks.round_sealed() {
                let _ = host.publish_uploaded_slot(index, handle, key);
            }
            stats.seal_us += sealing.elapsed().as_micros() as u64;
            if end.removed {
                end.served = false;
                end.at_now = pos + 1;
                break;
            }
            if !served {
                end.served = false;
                end.at_now = pos + 1;
                break;
            }
            pos = stop;
        }
        sync.shards = Some(stats);
        end
    }
}

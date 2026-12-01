//! Card placement of the copies the early walk made (`VICTORY_HEAP_EARLY`, HEAPPASS1d).
//!
//! The walk makes the PC's side of a title buffer's copy ahead of the first pass, and never a side in the card's memory: the
//! card's copies go first come, first served under one cap ([`super::card_limits`]), and a walk that sees the heap in the
//! order the title wrote it, small tables first, spent the cap on 2,956 small copies where the pass's order gives it to ~690,
//! mostly big ones (heappass1b: the lane then waited 35-60 ms a frame for the write-backs of small buffers' shader writes).
//!
//! The first ask for such a copy after the walk ([`super::find`], whoever it is: the pass looking at a slot in its order, a
//! draw) has it placed here, once: [`super::card_for`], the very decision the making of the copy would have taken then, with
//! the same cap, line and budget. If the card gives room, a copy with a card side (a new PC staging buffer, the card's buffer)
//! takes the old one's place in the table of buffers, as the heat's promotion does it ([`super::promote`]), and the old copy
//! is retired once the lists that hold it are done; the slots the walk made over the old copy show another buffer than the
//! one the pass brings up to date, which the pass finds and makes again ([`crate::draw`]: `HostHeap::shows`). If the card
//! gives none, the copy stays as it is: what the making of it would have left. A copy that is not movable (shaders write it,
//! in place, a window) is left as it is too. The copy has never been taken (nothing but a pass or a draw refreshes it), so
//! nothing is lost by making its replacement fresh: every page of it is stale, as for any copy just made.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use super::{
    Card, Shadow, buffers_for, buffers_read, card_for, carded_note, changed, keep_quiet, promote,
};

/// Copies given a card side, their bytes, copies left as they were, microseconds spent.
static PLACED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) fn stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| PLACED[i].load(Relaxed))
}

/// What the first ask for `old` makes of it: the copy that takes its place, or `None`.
pub(super) fn place(old: &Arc<Shadow>) -> Option<Arc<Shadow>> {
    let began = std::time::Instant::now();
    let made = place_card(old);
    PLACED[3].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    if made.is_none() {
        PLACED[2].fetch_add(1, Relaxed);
    }
    made
}

fn place_card(old: &Arc<Shadow>) -> Option<Arc<Shadow>> {
    if !promote::movable(old) {
        return None;
    }
    // Where it lies in the table of buffers, how far it reaches, and whether the buffer is in a heap the title's CPU cannot write.
    let (key, end, gpu_only) = {
        let map = buffers_read();
        let (key, entry) = map
            .range((old.start, 0)..=(old.start, usize::MAX))
            .find(|(_, e)| e.shadow.as_ref().is_some_and(|c| c.id == old.id))?;
        (*key, entry.end, entry.gpu_only)
    };
    let size = old.len.next_multiple_of(1 << 16);
    let (staging, data) = crate::host::host()?.shared_buffer(size)?;
    // (The card's rules, as the making of the copy asks them; none: `staging` is let go and the copy stays as it is.)
    let on_card = card_for(size)?;
    crate::host::name(&on_card, || {
        format!("title buffer {:#x}+{:#x} on the card", old.start, old.len)
    });
    // SAFETY: a live buffer.
    let gpu = unsafe { on_card.GetGPUVirtualAddress() };
    let card = Card {
        staging,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        direct: Mutex::default(),
        direct_n: Default::default(),
        touched: Default::default(),
        me: Default::default(),
        size,
    };
    let mut shadow = Shadow::new(on_card, data, gpu, old.start, old.len);
    shadow.card = Some(card);
    shadow.origin = old.id;
    keep_quiet(&shadow, gpu_only);
    let new = Arc::new(shadow);
    carded_note(&new);
    let replaced = {
        let mut map = buffers_for(9);
        let entry = map.get_mut(&key)?;
        if entry.end != end
            || !entry
                .shadow
                .as_ref()
                .is_some_and(|c| c.id == old.id && promote::movable(c))
        {
            // (Lost: the buffer was registered anew or the copy changed meanwhile; `new` is dropped, its bytes uncounted.)
            return None;
        }
        changed(old.start, end);
        old.superseded.store(true, Relaxed);
        entry.shadow.replace(new.clone())
    };
    // (Lists recorded before hold it still; the rest let it go when no submission is running.)
    if let Some(replaced) = replaced {
        crate::host::retire(replaced);
    }
    PLACED[0].fetch_add(1, Relaxed);
    PLACED[1].fetch_add(size, Relaxed);
    Some(new)
}

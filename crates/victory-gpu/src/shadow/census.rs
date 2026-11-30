//! The copies' side of the SHARE census (`VICTORY_SHARE=census`, [`crate::sharecensus`]): every copy of the three tables,
//! with the physical run the title's views give its range.

use std::sync::Arc;

use super::{EXACT, LOOSE, Shadow};
use crate::sharecensus::{CopyInfo, Kind};

impl Shadow {
    /// What the census says of the copy (the walk's numbers, no change to it).
    fn census_info(&self, kind: Kind) -> CopyInfo {
        let card = self.card.as_ref().map(|c| c.size);
        CopyInfo {
            id: self.id,
            start: self.start,
            len: self.len,
            kind,
            card: card.is_some(),
            written: self.written(),
            vram: card.unwrap_or(0),
            // (A copy in the card's memory keeps its CPU side in the staging buffer, of the card side's size.)
            ram: card.unwrap_or(self.len),
            run: crate::sharecensus::Run::Unmapped,
        }
    }
}

/// The copies there are now, once each, with their runs in the title's views.
pub(crate) fn census_copies() -> Vec<CopyInfo> {
    let mut all: Vec<Arc<Shadow>> = Vec::new();
    let mut kinds: Vec<Kind> = Vec::new();
    {
        let map = super::buffers_read();
        for entry in map.values() {
            if let Some(shadow) = &entry.shadow {
                all.push(shadow.clone());
                kinds.push(Kind::Buffer);
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        for shadow in loose.values() {
            all.push(shadow.clone());
            kinds.push(Kind::Window);
        }
    }
    {
        let exact = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        for (shadow, _) in exact.1.values() {
            all.push(shadow.clone());
            kinds.push(Kind::Exact);
        }
    }
    let mut copies: Vec<CopyInfo> = all
        .iter()
        .zip(kinds)
        .map(|(s, kind)| s.census_info(kind))
        .collect();
    // (A copy that is in two tables at once, for a moment of a swap, once.)
    copies.sort_by_key(|c| (c.id, c.kind as u8));
    copies.dedup_by_key(|c| c.id);
    let spans: Vec<(u64, u64)> = copies.iter().map(|c| (c.start, c.len)).collect();
    for (copy, run) in copies.iter_mut().zip(crate::inplace::physical_runs(&spans)) {
        copy.run = run;
    }
    copies
}

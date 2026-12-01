//! Copies of title memory moved to the card, and off it, at run time by what the lists bind of them (`VICTORY_HEAT=1`; the
//! decision is [`crate::heat`]).
//!
//! A pass of the heat thread, every half second:
//!
//! 1. takes what the lists bound of each copy since the last pass ([`crate::heat::Cell::roll`]) and makes a candidate of it;
//! 2. reads the card's memory (`Host::video_memory`: the budget less what DLSS and frame generation keep, and what the
//!    process uses) and the room the textures have over the floor under which they get no level;
//! 3. asks [`crate::heat::plan`] what to move and the governor ([`crate::heat::Governor`]) for every byte of card memory
//!    it is to take, which refuses past the line, past the textures' margin and past its own cap;
//! 4. for each copy to promote: makes a new copy of the same title memory with a side in the card's memory, fills it from
//!    title memory ahead, in the ranges the lists bound (the same `Shadow::update` a list's refresh makes; what changes on
//!    the CPU's side goes up to the card with the next submission's sends, on the copy queue if `VICTORY_SEND_COPYQ` says
//!    so, as for every copy in the card's memory), and only then puts it in the table in place of the old one;
//! 5. for each copy to give back: the same the other way, a copy in the PC's memory in place of the one on the card.
//!
//! **Coherence.** A copy is title memory's mirror; nothing else is the truth. The new copy is brought up to date from title
//! memory by the same write-watch machinery as any copy (a fresh copy has every page stale), so a write of the title's CPU
//! before or after the swap is seen by it as by any copy, and whatever a list binds is refreshed and sent before the list
//! runs. The old copy stays alive as long as lists recorded before the swap hold it, and its refreshes and sends go on for
//! them; it is not in the tables, so nothing recorded after the swap names it. That is why only copies no shader is
//! declared to write are moved: for a copy shaders write, a list recorded before the swap may still write the old copy's
//! buffer while a list recorded after it reads the new one, and what the first wrote reaches title memory only after it has
//! run. Such a copy cannot change places without every list that holds it being done, and the lists that hold it are always
//! some (they hold it until reset). A write declared to a replaced copy anyway (a list that had looked the old one up and
//! declares it after) is counted ([`crate::heat::incident`], must be 0) and puts back everything promoted.
//!
//! Tables: the swap is made under the table's own lock, and the answers threads remember of title memory are stamped by
//! [`super::world`]/[`super::changed`], as for a window let go ([`super::let_go_idle`]) or a buffer taken out in place.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{
    CARD_BYTES, Card, LOOSE, Shadow, buffers_for, buffers_read, card_limits, carded_note, changed,
    moved,
};
use crate::heat::{self, Cand, Governor, Inputs, Params, Refusal, stat};

/// Where a copy lies in the tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    /// A title buffer, as [`super::BUFFERS`] keys it.
    Buffer { start: u64, resource: usize },
    /// A window outside buffers, as [`LOOSE`] keys it.
    Window { start: u64, len: u64 },
}

/// A copy a pass looked at.
struct Seen {
    cand: Cand,
    key: Key,
    /// A buffer's end: what a copy of it is made with.
    end: u64,
}

/// What a pass keeps from one to the next.
struct State {
    governor: Governor,
    last_frame: u64,
    /// The pass's time before which nothing is promoted (after an incident).
    halted_until: u64,
    /// The switch was on at the last pass.
    was_on: bool,
    /// Copies moved so far, for saying the first ones.
    said: u64,
    /// `VICTORY_PLACE_SCORE`: the swaps' state machine, and whether it was on at the last pass.
    score: crate::placescore::Machine,
    was_score: bool,
    /// The buffers whose copies a swap put back in the PC's memory (key, end), the latest 512: an incident puts them on the card
    /// again.
    demoted: Vec<(Key, u64)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    governor: Governor::new(),
    last_frame: 0,
    halted_until: 0,
    was_on: false,
    said: 0,
    score: crate::placescore::Machine::new(),
    was_score: false,
    demoted: Vec::new(),
});

/// Whether a shader's write to the copy makes it unfit to move (see the module).
fn movable(shadow: &Shadow) -> bool {
    !shadow.written()
        && !shadow.changes_only.load(Ordering::Relaxed)
        && !shadow.superseded.load(Ordering::Relaxed)
        && shadow.place.is_none()
        && !shadow.mapped
        // (The compare counts in 32 bits: no card copy of a title buffer of a gibibyte or more.)
        && shadow.len < (1 << 30)
}

/// The bytes the copy takes, or would take, of the card's memory.
fn card_bytes_of(shadow: &Shadow) -> u64 {
    match &shadow.card {
        Some(card) => card.size,
        None if shadow.window => shadow.len,
        None => shadow.len.next_multiple_of(1 << 16),
    }
}

/// What the lists bound of a copy since the last pass.
fn look(shadow: &Arc<Shadow>, key: Key, end: u64, frames: f64, p: &Params) -> Option<Seen> {
    // Title memory in place has nothing to move; a window in the card's memory the CPU maps is there already.
    if shadow.place.is_some() || shadow.mapped {
        return None;
    }
    let rolled = shadow.heat.roll(frames, p.bind_us);
    let cand = Cand {
        id: shadow.id,
        bytes: card_bytes_of(shadow),
        us: rolled.us,
        idle: rolled.idle,
        on_card: shadow.card.is_some(),
        promoted: shadow.promoted,
        movable: movable(shadow),
    };
    Some(Seen { cand, key, end })
}

/// Every copy in the tables, looked at.
fn scan(frames: f64, p: &Params) -> Vec<Seen> {
    // The copies are taken under the tables' locks and looked at after them: the recording threads that make a copy wait
    // for the write lock, and a look at five thousand copies is not theirs to wait for.
    let buffers: Vec<(Key, u64, Arc<Shadow>)> = {
        let map = buffers_read();
        map.iter()
            .filter_map(|(key, entry)| {
                let shadow = entry.shadow.as_ref()?;
                Some((
                    Key::Buffer {
                        start: key.0,
                        resource: key.1,
                    },
                    entry.end,
                    shadow.clone(),
                ))
            })
            .collect()
    };
    let windows: Vec<(Key, Arc<Shadow>)> = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .map(|(&(start, len), shadow)| (Key::Window { start, len }, shadow.clone()))
            .collect()
    };
    let mut seen = Vec::with_capacity(buffers.len() + windows.len());
    for (key, end, shadow) in &buffers {
        seen.extend(look(shadow, *key, *end, frames, p));
    }
    for (key, shadow) in &windows {
        seen.extend(look(shadow, *key, shadow.start + shadow.len, frames, p));
    }
    seen
}

/// A copy in the PC's memory, as every copy is made without a card side (`make_copy`, `make_loose`).
fn make_pc(key: Key, end: u64) -> Option<Arc<Shadow>> {
    let host = crate::host::host()?;
    match key {
        Key::Buffer { start, .. } => {
            let len = end - start;
            let size = len.next_multiple_of(1 << 16);
            let (buffer, data) = host.shared_buffer(size)?;
            crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Arc::new(Shadow::new(buffer, data, gpu, start, len)))
        }
        Key::Window { start, len } => {
            let (buffer, data) = host.shared_buffer(len)?;
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, start, len);
            shadow.window = true;
            Some(Arc::new(shadow))
        }
    }
}

/// A copy with a side in the card's memory, its bytes counted as promoted from here until it is dropped.
fn make_card(key: Key, end: u64) -> Option<Arc<Shadow>> {
    let host = crate::host::host()?;
    let (start, len, size, window) = match key {
        Key::Buffer { start, .. } => (
            start,
            end - start,
            (end - start).next_multiple_of(1 << 16),
            false,
        ),
        Key::Window { start, len } => (start, len, len, true),
    };
    let (staging, data) = host.shared_buffer(size)?;
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x}"));
    let on_card: ID3D12Resource = host.uav_buffer(size)?;
    crate::host::name(&on_card, || {
        format!("title memory {start:#x}+{len:#x} on the card (heat)")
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
    let mut shadow = Shadow::new(on_card, data, gpu, start, len);
    shadow.window = window;
    shadow.card = Some(card);
    shadow.promoted = true;
    heat::promoted_add(size);
    let shadow = Arc::new(shadow);
    carded_note(&shadow);
    Some(shadow)
}

impl Shadow {
    /// Brings this copy, made to take the place of `old`, up to date from title memory in the ranges `old`'s lists bound
    /// lately, so that the sends of the next submission take them to the card before the first list that binds this copy
    /// is recorded. What changes in title memory after is taken by the refresh of that list, as for any copy. Returns the
    /// bytes copied.
    pub(crate) fn fill_ahead(&self, old: &Shadow) -> u64 {
        let mut done = 0u64;
        for (a, b) in old.heat.runs(self.len) {
            let (from, to) = (self.start + a, self.start + b.min(self.len));
            if from < to {
                done += self.update(from as usize, (to - from) as usize) as u64;
            }
        }
        done
    }
}

/// Why a move was not made.
#[derive(Debug, PartialEq, Eq)]
enum Why {
    /// The copy was let go, replaced or written meanwhile.
    Lost,
    /// The card or the PC could not make the buffers.
    Failed,
}

/// The copy now in the tables at `key`, if it is the one numbered `id` and may still be moved.
fn current(key: Key, id: u64) -> Option<Arc<Shadow>> {
    let found = match key {
        Key::Buffer { start, resource } => buffers_read()
            .get(&(start, resource))
            .and_then(|e| e.shadow.clone()),
        Key::Window { start, len } => LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(start, len))
            .cloned(),
    };
    found.filter(|s| s.id == id && movable(s))
}

/// `new` takes `old`'s place in the tables, if `old` is still there and still may be moved (checked again under the
/// table's lock). On success the old copy goes to the retired ones.
fn swap_in(key: Key, end: u64, old: &Arc<Shadow>, new: &Arc<Shadow>) -> Result<(), Why> {
    let replaced = match key {
        Key::Buffer { start, resource } => {
            let mut map = buffers_for(9);
            let entry = map.get_mut(&(start, resource)).ok_or(Why::Lost)?;
            if entry.end != end
                || !entry
                    .shadow
                    .as_ref()
                    .is_some_and(|c| c.id == old.id && movable(c))
            {
                return Err(Why::Lost);
            }
            changed(start, end);
            old.superseded.store(true, Ordering::Relaxed);
            entry.shadow.replace(new.clone())
        }
        Key::Window { start, len } => {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            if !map
                .get(&(start, len))
                .is_some_and(|c| c.id == old.id && movable(c))
            {
                return Err(Why::Lost);
            }
            changed(start, start + len);
            old.superseded.store(true, Ordering::Relaxed);
            let replaced = map.insert((start, len), new.clone());
            moved(9);
            replaced
        }
    };
    // (Lists recorded before hold it still; the rest let it go when no submission is running.)
    if let Some(replaced) = replaced {
        crate::host::retire(replaced);
    }
    Ok(())
}

/// The first few moves, then every 16th, are said.
fn say(st: &mut State, what: &str, seen: &Seen, extra: &str) {
    st.said += 1;
    if st.said <= 32 || st.said.is_multiple_of(16) {
        let (start, len) = match seen.key {
            Key::Buffer { start, .. } => (start, seen.end - start),
            Key::Window { start, len } => (start, len),
        };
        tracing::info!(
            "heat: {what} {} {start:#x}+{len:#x} ({} KiB of the card's memory, {:.1} us a frame by what the lists bind){extra}, frame {}",
            if matches!(seen.key, Key::Window { .. }) {
                "window"
            } else {
                "buffer"
            },
            seen.cand.bytes >> 10,
            seen.cand.us,
            crate::frame::current()
        );
    }
}

/// `seen` goes to the card.
fn promote(seen: &Seen) -> Result<u64, Why> {
    let old = current(seen.key, seen.cand.id).ok_or(Why::Lost)?;
    let new = make_card(seen.key, seen.end).ok_or(Why::Failed)?;
    let filled = new.fill_ahead(&old);
    // (If the swap is lost the new copy is dropped here, and its bytes are no longer counted.)
    swap_in(seen.key, seen.end, &old, &new)?;
    Ok(filled)
}

/// `seen` goes back to the PC's memory.
fn demote(seen: &Seen) -> Result<(), Why> {
    let old = current(seen.key, seen.cand.id).ok_or(Why::Lost)?;
    let new = make_pc(seen.key, seen.end).ok_or(Why::Failed)?;
    swap_in(seen.key, seen.end, &old, &new)
}

/// Gives back what a promotion put on the card (the switch is off, or an incident).
fn release_all(frames: f64, p: &Params) {
    if heat::promoted_bytes() == 0 {
        return;
    }
    let mut n = 0u64;
    for seen in scan(frames, p)
        .iter()
        .filter(|s| s.cand.on_card && s.cand.promoted && s.cand.movable)
    {
        if demote(seen).is_ok() {
            stat::add(stat::DEMOTED, 1);
            stat::add(stat::DEMOTED_BYTES, seen.cand.bytes);
            n += 1;
        }
    }
    if n > 0 {
        tracing::info!(
            "heat: {n} promoted copies put back in the PC's memory (the switch is off or a write was declared to a replaced copy)"
        );
    }
}

/// An incident (a write was declared to a copy a swap had replaced): the copies the swaps put back in the PC's memory go to the
/// card again, as far as they are still read-only and there is room, so that nothing a swap did is left in place on a copy that
/// shaders may write.
fn restore_demoted(st: &mut State) {
    let list = std::mem::take(&mut st.demoted);
    let Some(host) = crate::host::host() else {
        return;
    };
    let p = heat::params();
    let mut n = 0u64;
    for (key, end) in list {
        let Key::Buffer { start, resource } = key else {
            continue;
        };
        let current = buffers_read()
            .get(&(start, resource))
            .and_then(|e| e.shadow.clone());
        let Some(current) = current else { continue };
        if current.card.is_some() || !movable(&current) {
            continue;
        }
        let seen = Seen {
            cand: Cand {
                id: current.id,
                bytes: card_bytes_of(&current),
                us: 0.0,
                idle: 0,
                on_card: false,
                promoted: false,
                movable: true,
            },
            key,
            end,
        };
        if room_for(host, seen.cand.bytes, p) && promote(&seen).is_ok() {
            n += 1;
        }
    }
    if n > 0 {
        tracing::info!(
            "place score: {n} copies the swaps had put back in the PC's memory are on the card again (an incident)"
        );
    }
}

/// What the machine of `VICTORY_PLACE_SCORE` held back, for the line.
pub(super) fn score_held() -> crate::placescore::Held {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).score.held
}

/// Whether the card has room for `bytes` more under the line the governor draws (the old copy of a swap stays alive until the lists
/// that hold it are done, so the new one is counted on top).
fn room_for(host: &crate::host::Host, bytes: u64, p: &heat::Params) -> bool {
    let Some(memory) = host.video_memory() else {
        return false;
    };
    let inputs = Inputs {
        budget: memory[0],
        used: memory[1].saturating_add(bytes),
        tex_room: crate::resource::headroom_over_tail(Some(memory)),
    };
    inputs.used <= heat::ceiling(p, &inputs)
        && inputs.tex_room >= i64::try_from(bytes).unwrap_or(i64::MAX)
}

/// One pass of `VICTORY_PLACE_SCORE` (see `crate::placescore`): the buffers' copies no shader is declared to write are ranked by
/// what the lists bind of them, per MiB of card memory, and a copy off the card that is better than the worst it would
/// replace, by a margin and for several passes, takes the place of the worst ones; what the cap leaves free is filled first.
/// The card's use does not grow past that room, and nothing is put on it under pressure.
fn score_pass(st: &mut State, frames: f64) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let p = heat::params();
    let (m, c) = (crate::placescore::model(), crate::placescore::cfg());
    let seen = scan(frames, p);
    let Some(memory) = host.video_memory() else {
        return;
    };
    let inputs = Inputs {
        budget: memory[0],
        used: memory[1],
        tex_room: crate::resource::headroom_over_tail(Some(memory)),
    };
    let pressure = inputs.used > heat::ceiling(p, &inputs) || crate::room::distressed();
    // The buffers, by the key the title's table has them under (it stays when a swap gives a buffer a new copy), and whether the
    // title made each with unordered access (one lock for all).
    let keyed: Vec<(&Seen, (u64, usize))> = seen
        .iter()
        .filter_map(|s| match s.key {
            Key::Buffer { start, resource } => Some((s, (start, resource))),
            Key::Window { .. } => None,
        })
        .collect();
    let keys: Vec<(u64, usize)> = keyed.iter().map(|(_, k)| *k).collect();
    let uavs = crate::placescore::uav_flags(&keys);
    let items: Vec<crate::placescore::Item> = keyed
        .iter()
        .zip(uavs)
        .map(|((s, key), uav)| crate::placescore::Item {
            id: s.cand.id,
            key: *key,
            bytes: s.cand.bytes,
            us: s.cand.us,
            on_card: s.cand.on_card,
            movable: s.cand.movable,
            uav,
        })
        .collect();
    // What the cap leaves free: counted as `card_room_for` counts it (first-come and promoted bytes), less what the plan keeps for
    // its members that have not asked.
    let (_, most) = card_limits();
    let slack = crate::placescore::slack_of(
        most,
        CARD_BYTES[0].load(Ordering::Relaxed),
        heat::promoted_bytes(),
        crate::placescore::reserved(crate::host::now_ms()),
    );
    let moves = st.score.step(&items, slack, pressure, m, c);
    if moves.is_empty() {
        return;
    }
    let by_id: std::collections::HashMap<u64, usize> = seen
        .iter()
        .enumerate()
        .map(|(i, s)| (s.cand.id, i))
        .collect();
    let mut counted_pressure = false;
    'moves: for mv in moves {
        use crate::placescore as ps;
        let (id, victims) = match mv {
            ps::Move::Fill { promote } => (promote, Vec::new()),
            ps::Move::Swap { promote, demote } => (promote, demote),
        };
        let Some(&at) = by_id.get(&id) else { continue };
        let s = &seen[at];
        if !room_for(host, s.cand.bytes, p) {
            // (Once a pass.)
            if !counted_pressure {
                counted_pressure = true;
                st.score.held.pressure += 1;
            }
            continue;
        }
        match promote(s) {
            Ok(_) => {
                ps::count(ps::PROMOTED, 1);
                ps::count(ps::PROMOTED_BYTES, s.cand.bytes);
                say(st, "score: put on the card", s, "");
            }
            Err(Why::Lost) => {
                ps::count(ps::LOST, 1);
                continue;
            }
            Err(Why::Failed) => {
                ps::count(ps::FAILED, 1);
                continue;
            }
        }
        for v in victims {
            let Some(&vat) = by_id.get(&v) else { continue };
            let vs = &seen[vat];
            match demote(vs) {
                Ok(()) => {
                    ps::count(ps::DEMOTED, 1);
                    ps::count(ps::DEMOTED_BYTES, vs.cand.bytes);
                    say(st, "score: put back in the PC's memory", vs, "");
                    // (Kept to be put back on the card if an incident says a demoted copy was written.)
                    if st.demoted.len() >= 512 {
                        st.demoted.remove(0);
                    }
                    st.demoted.push((vs.key, vs.end));
                }
                // A victim that was written meanwhile stays on the card, and the card now holds the new copy as well: no more
                // swaps this pass (a later pass pays it back).
                Err(Why::Lost) => {
                    ps::count(ps::LOST, 1);
                    break 'moves;
                }
                Err(Why::Failed) => ps::count(ps::FAILED, 1),
            }
        }
    }
}

/// One pass of the heat thread (see the module).
pub(crate) fn heat_pass() {
    let Some(host) = crate::host::host() else {
        return;
    };
    let base = heat::params();
    let p = base;
    let now = crate::host::now_ms();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(st.last_frame);
    // (A title that runs no frames, loading or paused, keeps its heat as it is. The first pass only notes the frame.)
    if frames == 0 || st.last_frame == 0 {
        st.last_frame = frame;
        return;
    }
    st.last_frame = frame;
    stat::add(stat::PASSES, 1);
    let frames = frames as f64;
    if heat::RELEASE.swap(false, Ordering::Relaxed) {
        // A minute without promotions: whatever made the incident is not gone.
        st.halted_until = now + 60_000;
        tracing::warn!(
            "heat: a write was declared to a copy a promotion had replaced; everything promoted is put back and nothing is promoted for a minute"
        );
        release_all(frames, p);
        if st.was_score {
            restore_demoted(&mut st);
        }
    }
    if !heat::on() {
        if crate::placescore::swaps() {
            // (`VICTORY_PLACE_SCORE`: swaps at the same cadence, by the score; what it promoted is given back when it goes off.)
            st.was_score = true;
            // (After an incident nothing is moved for a minute, as for the heat.)
            if now >= st.halted_until {
                score_pass(&mut st, frames);
            }
            return;
        }
        if st.was_on || st.was_score {
            st.was_on = false;
            st.was_score = false;
            release_all(frames, p);
        }
        return;
    }
    st.was_on = true;
    let memory = host.video_memory();
    // With `VICTORY_PLACE_AUTO` the numbers come from the room the card gives now (`crate::placeauto`): the pool of windows and
    // promotions, the line, the textures' margin, and the give-back of first-come copies.
    let auto_params;
    let p: &Params = if crate::placeauto::on() {
        let budget = memory.map_or(0, |m| m[0]);
        crate::placeauto::note_budget(budget);
        auto_params = crate::placeauto::heat_params(
            base,
            budget,
            crate::room::distressed(),
            super::WINDOW_CARD_BYTES.load(Ordering::Relaxed),
            crate::placeauto::config(),
        );
        &auto_params
    } else {
        base
    };
    let seen = scan(frames, p);
    let cands: Vec<Cand> = seen.iter().map(|s| s.cand.clone()).collect();
    // What the pass saw, for the line.
    {
        use heat::{
            LAST, LAST_HOT, LAST_HOT_BYTES, LAST_HOT_US, LAST_OURS, LAST_OURS_BYTES, LAST_OURS_US,
            LAST_TRACKED,
        };
        let ours: Vec<&Cand> = cands.iter().filter(|c| c.on_card && c.promoted).collect();
        let hot: Vec<&Cand> = cands
            .iter()
            .filter(|c| !c.on_card && c.movable && c.us >= p.min_us && c.score() >= p.min_score)
            .collect();
        LAST[LAST_TRACKED].store(cands.len() as u64, Ordering::Relaxed);
        LAST[LAST_OURS].store(ours.len() as u64, Ordering::Relaxed);
        LAST[LAST_OURS_BYTES].store(ours.iter().map(|c| c.bytes).sum(), Ordering::Relaxed);
        LAST[LAST_OURS_US].store(
            ours.iter().map(|c| (c.us * 1e3) as u64).sum(),
            Ordering::Relaxed,
        );
        LAST[LAST_HOT].store(hot.len() as u64, Ordering::Relaxed);
        LAST[LAST_HOT_BYTES].store(hot.iter().map(|c| c.bytes).sum(), Ordering::Relaxed);
        LAST[LAST_HOT_US].store(
            hot.iter().map(|c| (c.us * 1e3) as u64).sum(),
            Ordering::Relaxed,
        );
        // What is hot and cannot move because shaders write it: the size of the part this switch leaves alone.
        let written: Vec<&Cand> = cands
            .iter()
            .filter(|c| !c.on_card && !c.movable && c.us >= p.min_us)
            .collect();
        stat::add(stat::SKIPPED_WRITTEN, written.len() as u64);
        stat::add(
            stat::SKIPPED_WRITTEN_US,
            written.iter().map(|c| (c.us * 1e3) as u64).sum(),
        );
    }
    let Some(memory) = memory else {
        // No budget to hold to: nothing is promoted.
        return;
    };
    let tex_room = crate::resource::headroom_over_tail(Some(memory));
    let inputs = Inputs {
        budget: memory[0],
        used: memory[1],
        tex_room,
    };
    {
        use heat::{LAST, LAST_LINE_MB, LAST_PEAK_USED_MB, LAST_TEX_MB, LAST_USED_MB};
        let ceiling = heat::ceiling(p, &inputs);
        LAST[LAST_USED_MB].store(inputs.used >> 20, Ordering::Relaxed);
        LAST[LAST_LINE_MB].store(ceiling >> 20, Ordering::Relaxed);
        LAST[LAST_TEX_MB].store(
            if tex_room == i64::MAX {
                u64::MAX
            } else {
                (tex_room >> 20).max(0) as u64
            },
            Ordering::Relaxed,
        );
        LAST[LAST_PEAK_USED_MB].fetch_max(inputs.used >> 20, Ordering::Relaxed);
        if inputs.used > ceiling && heat::promoted_bytes() > 0 {
            stat::add(stat::OVER_LINE, 1);
        }
    }
    let halted = now < st.halted_until;
    let over = inputs.used.saturating_sub(heat::ceiling(p, &inputs));
    // The pressure on the card (`VICTORY_PLACE_AUTO`): the line, the textures' margin, the textures on screen that wait for
    // tiles. What can move goes back, coldest first, and nothing is promoted while it lasts.
    let pressure = crate::placeauto::on().then(|| {
        let on_screen = crate::priority::reclaim_need(
            crate::resource::headroom_lately(),
            crate::tiles::hot_want(),
        );
        crate::placeauto::pressure(&inputs, p, on_screen)
    });
    let over = match &pressure {
        Some(pr) => {
            let movable_held: u64 = cands
                .iter()
                .filter(|c| c.on_card && c.movable)
                .map(|c| c.bytes)
                .sum();
            crate::placeauto::to_free(pr, movable_held).max(over)
        }
        None => over,
    };
    let promoted = heat::promoted_bytes();
    let room = if halted {
        0
    } else {
        st.governor.room(now, &inputs, p, promoted)
    };
    let mut plan = heat::plan(&cands, room, over, p);
    if halted {
        // (Everything promoted was put back when it began; nothing is moved until it ends.)
        plan.promote.clear();
        plan.demote.clear();
    }
    stat::add(stat::UNFUNDED_BYTES, plan.unfunded);
    let by_id: std::collections::HashMap<u64, usize> = seen
        .iter()
        .enumerate()
        .map(|(i, s)| (s.cand.id, i))
        .collect();
    // Back first: what goes frees the card for the passes after.
    let mut gave_back = 0u64;
    for id in &plan.demote {
        let Some(&at) = by_id.get(id) else { continue };
        let s = &seen[at];
        match demote(s) {
            Ok(()) => {
                stat::add(stat::DEMOTED, 1);
                stat::add(stat::DEMOTED_BYTES, s.cand.bytes);
                gave_back += s.cand.bytes;
                say(
                    &mut st,
                    if s.cand.promoted {
                        "put back"
                    } else {
                        "gave back the first-come copy of"
                    },
                    s,
                    "",
                );
            }
            Err(Why::Lost) => stat::add(stat::LOST_RACE, 1),
            Err(Why::Failed) => stat::add(stat::FAILED, 1),
        }
    }
    if let Some(pr) = &pressure {
        crate::placeauto::pass_done(pr, if pr.total() > 0 { gave_back } else { 0 });
    }
    for id in &plan.promote {
        let Some(&at) = by_id.get(id) else { continue };
        let s = &seen[at];
        // The card as it is now: the one the pass began with is some milliseconds old.
        let Some(memory) = host.video_memory() else {
            break;
        };
        let inputs = Inputs {
            budget: memory[0],
            used: memory[1],
            tex_room: crate::resource::headroom_over_tail(Some(memory)),
        };
        if let Err(why) = st
            .governor
            .grant(now, &inputs, p, heat::promoted_bytes(), s.cand.bytes)
        {
            let (n, b) = match why {
                Refusal::Cap => (stat::REFUSED_CAP, stat::REFUSED_CAP_BYTES),
                Refusal::Textures => (stat::REFUSED_TEXTURES, stat::REFUSED_TEXTURES_BYTES),
                Refusal::Line => (stat::REFUSED_LINE, stat::REFUSED_LINE_BYTES),
            };
            stat::add(n, 1);
            stat::add(b, s.cand.bytes);
            // The rest are no smaller a step: the next pass looks again.
            break;
        }
        match promote(s) {
            Ok(filled) => {
                stat::add(stat::PROMOTED, 1);
                stat::add(stat::PROMOTED_BYTES, s.cand.bytes);
                stat::add(stat::FILLED_BYTES, filled);
                say(
                    &mut st,
                    "promoted",
                    s,
                    &format!(", {} KiB filled ahead", filled >> 10),
                );
            }
            Err(why) => {
                // (Its card bytes are counted again by the card's own use if it was made; if it was not, the grant is undone.)
                st.governor.undo(s.cand.bytes);
                match why {
                    Why::Lost => stat::add(stat::LOST_RACE, 1),
                    Why::Failed => stat::add(stat::FAILED, 1),
                }
            }
        }
    }
}

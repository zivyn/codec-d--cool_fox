//! One execution for a run of per-object executions (`VICTORY_INDIRECT_FOLD=1`;
//! off by default; one of the switches `VICTORY_AB` can flip).
//!
//! The title draws its objects one execution each (one record, no count), and
//! between two it sets what is the object's: root constants, descriptor
//! tables, root views. The host makes one `ExecuteIndirect` of each (4.5
//! microseconds on the card, ~4,000 a frame). A run of them that only
//! differ in the user data of their stages (constants and the offsets of
//! tables in the view heap: what the host puts in one root parameter a
//! stage) is made one execution of a command signature that sets those
//! dwords in front of each record: `[root arguments, record]` a command,
//! `max` the number of executions. The batched clamp (`crate::indirect::batch`)
//! writes the commands: it gives each job its root arguments, which the
//! CPU puts in the table's memory when the run ends ([`State::fold_make`]).
//!
//! What is the same for all of a run (nothing between its executions but
//! the title's root settings, uploads and the pipeline it already has): the
//! pipeline, the signature, the targets and render state (no call that
//! changes them lies between); the title's root views (a view is a
//! descriptor table in the host root signature, which no signature can
//! set; [`State::fold_views`]), except the root SRVs the shaders read through
//! the view heap (`VICTORY_FOLD_VIEWS`, below); the shape of the user data.
//! What differs is the user-data dwords of the stages, which the run's
//! commands set: the dwords of each block that differ in the run, each
//! stretch of them one root argument ([`ranges`]). A call that would end a
//! run is the head of the next.
//!
//! Root views: a title root SRV that the shader reads through the view heap
//! (`VICTORY_VIEW_INDEX=1` or `VICTORY_FOLD_VIEWS=1` when the program is
//! translated: `victory_shader::emit::USER_ROOT_VIEW_INDEX`) is not a root
//! parameter of the host: the heap slot of its one-view slot is a dword of
//! the user data, like the constants, so the views of two calls may differ
//! in a run (`VICTORY_FOLD_VIEWS=1`, flipped by the A/B: the views then end
//! a run as the tables did, though the shaders are the same).
//!
//! Root CBVs (`VICTORY_FOLD_CBV=1`): a title root CBV is a root descriptor of the host's root signature (not a
//! table), which a command signature can set (`CONSTANT_BUFFER_VIEW`, the GPU address in the command). With the
//! switch the CBVs of a run's calls may differ: the addresses the head set stay on the host list, the later calls
//! do not set theirs, and each command of the run sets the ones that differ from the head's, two dwords each, among
//! the constants it sets and by root parameter, as the runtime takes a signature's root arguments only by rising root
//! parameter ([`fold_args`], [`ordered_words`]). A call that sets another number of CBVs, or other root
//! parameters, is of another shape and ends the run, as other user data does.
//!
//! Order: the run is made when it ends, so the host commands the calls after
//! the first needed to be ready (a texture's transition to the state the
//! shaders read it in, a copy) come before the execution of all of them. For
//! draws that store to no buffer, with the same targets, that moves a
//! transition earlier than draws that never read that texture, or read it in the
//! same state: the depth target tested and also read is the exception, where
//! the state a draw needs differs, and a call that asks for another state than
//! the run's ends it ([`State::fold_depth`]); the root arguments of the calls after the
//! first are not set on the host list at all (their dwords are in the
//! commands).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;
use crate::indirect::batch::{self, SLOT};

/// Since the last line: runs made one, executions in them, root-argument
/// dwords in all their commands; runs ended by what the next call runs
/// with (pipeline, signature, roots, no room in the batch, its place),
/// by more root arguments than a command holds, by a call that asks the
/// depth target for another state, by another shape of user data; and,
/// of those ended by the roots, the ones ended by a root view (8), and by
/// what differs when it is (9 to 12: another pipeline or another number of
/// views, a root CBV, a root SRV, a root UAV; counted once each when more
/// than one differs), then the runs whose commands set a root CBV
/// (`VICTORY_FOLD_CBV`, 13), the CBV arguments in their commands (14), and
/// the runs that ended at a call of another pipeline, whatever else (15).
pub(crate) static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// The line of what the folds came to, per frame (with the one of the
/// executions: [`crate::list::runs_line`]).
pub(crate) fn line(frames: f64) {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if c.iter().sum::<u64>() == 0 || frames <= 0.0 {
        return;
    }
    let per = |v: u64| v as f64 / frames;
    tracing::info!(
        "folded executions per frame (VICTORY_INDIRECT_FOLD): {:.0} runs of {:.1} executions on average, {:.0} executions made {:.0} fewer, {:.1} root-argument dwords a command; runs ended by {:.0} other roots or pipeline ({:.0} of them by a root view), {:.0} no place, {:.0} too many arguments, {:.0} depth state, {:.0} another shape; of the ones ended by the views, {:.0} by another pipeline or number of views, {:.0} by a root CBV, {:.0} by a root SRV, {:.0} by a root UAV (more than one counts in each), and {:.0} ended at a call of another pipeline in all; {:.0} runs set root CBVs (VICTORY_FOLD_CBV) in {:.1} arguments a command",
        per(c[0]),
        c[1] as f64 / c[0].max(1) as f64,
        per(c[1]),
        per(c[1].saturating_sub(c[0])),
        c[2] as f64 / c[1].max(1) as f64,
        per(c[3]),
        per(c[8]),
        per(c[4]),
        per(c[5]),
        per(c[6]),
        per(c[7]),
        per(c[9]),
        per(c[10]),
        per(c[11]),
        per(c[12]),
        per(c[15]),
        per(c[13]),
        c[14] as f64 / c[1].max(1) as f64,
    );
}

/// The most executions of one run (a batch holds 256 jobs).
pub(crate) const MOST: u32 = 64;

/// Whether the root views the shaders read through the view heap may differ
/// in a run (`VICTORY_FOLD_VIEWS=1`; the A/B flips it). Read once for each
/// run, at its head ([`Run::views`]).
fn views_on() -> bool {
    crate::ab::live_flag!("VICTORY_FOLD_VIEWS")
}

/// Whether the root CBVs may differ in a run (`VICTORY_FOLD_CBV=1`; the A/B flips it). Read once for each run, at its
/// head ([`State::fold_step`]).
fn cbv_on() -> bool {
    crate::ab::live_flag!("VICTORY_FOLD_CBV")
}

/// The most root CBVs of one call a run keeps (more end it as another shape).
const MOST_CBVS: usize = 8;

/// The arguments a command of a run sets, in the order of its command signature: the root constants (root parameter,
/// first dword, dwords) of `ranges` and the root CBVs `cbvs` (root parameters; dwords 0 stands for the address, two dwords),
/// by root parameter: the command signature takes its root arguments by rising root parameter, as the runtime refuses
/// one that sets a root CBV before a constant of a lower parameter (WARP's `E_INVALIDARG`).
pub(crate) fn fold_args(ranges: &[(u32, u32, u32)], cbvs: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut args = ranges.to_vec();
    args.extend(cbvs.iter().map(|&param| (param, 0, 0)));
    args.sort_by_key(|&(param, first, _)| (param, first));
    args
}

/// The words a command of a run sets, in the order of `args` ([`fold_args`]): the dwords of the constants out of `call`'s
/// blocks (laid out as `layout`) and the address of each root CBV (`cbv_params`, the addresses of this call in
/// `cbv_call`), low dword first (the command signature takes a root CBV as 8 bytes).
pub(crate) fn ordered_words(
    layout: &[(u32, u32)],
    call: &[u32],
    cbv_params: &[u32],
    cbv_call: &[u64],
    args: &[(u32, u32, u32)],
) -> Vec<u32> {
    let mut words = Vec::with_capacity(args.iter().map(|a| a.2.max(2) as usize).sum());
    for &(param, first, count) in args {
        if count == 0 {
            if let Some(i) = cbv_params.iter().position(|&p| p == param) {
                words.push(cbv_call[i] as u32);
                words.push((cbv_call[i] >> 32) as u32);
            }
            continue;
        }
        let mut at = 0usize;
        for &(block, dwords) in layout {
            if block == param {
                words.extend_from_slice(&call[at + first as usize..at + (first + count) as usize]);
                break;
            }
            at += dwords as usize;
        }
    }
    words
}

/// The root parameters of the CBVs that differ (`vary`), out of those the head set.
pub(crate) fn cbv_varying(params: &[u32], vary: u32) -> Vec<u32> {
    params
        .iter()
        .enumerate()
        .filter(|(i, _)| vary >> i & 1 == 1)
        .map(|(_, &p)| p)
        .collect()
}

/// The title's root parameters of the root SRVs the shader of `t` reads
/// through the view heap.
pub(super) fn indexed_slots(t: &crate::pipeline::Translated) -> impl Iterator<Item = u8> + '_ {
    t.host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Other(victory_shader::emit::USER_ROOT_VIEW_INDEX))
        .map(|u| u.slot)
}

/// Whether a shader of the stage reads a root SRV through the view heap.
pub(super) fn indexes_views(stage: &crate::pipeline::host::Stage) -> bool {
    indexed_slots(stage.translated()).next().is_some()
}

/// Where the host is in making a run.
#[derive(Default)]
pub(super) enum Mode {
    #[default]
    Off,
    /// The stream says this many executions come (the next first) that
    /// may be one run: the next one begins it, if it can.
    Planned(u32),
    On(Box<Run>),
}

/// A run being made: the calls so far, their user data, their places.
pub(super) struct Run {
    /// What the stream still has to come of the run it planned.
    left: u32,
    // What the run is.
    kind: u32,
    /// The title's stride (for a run of one, which is made as it always was).
    stride: u32,
    compute: bool,
    pso: usize,
    root: ID3D12RootSignature,
    /// The title's root views, in the order of the stages.
    key: Vec<u64>,
    /// Whether the root views read through the view heap may differ in the
    /// run ([`views_on`] at its head); else `key` has them too.
    views: bool,
    /// Whether the root CBVs may differ in the run ([`cbv_on`] at its head; a run of draws only); else `key` has them.
    cbv: bool,
    /// The root parameter of each root CBV the head set, in the order `bind` sets them, and the GPU addresses of
    /// all the calls, one for each parameter, one call after the other.
    cbv_params: Vec<u32>,
    cbv_values: Vec<u64>,
    /// Bit i: the address of CBV i differs between calls.
    cbv_vary: u32,
    /// The CBVs of the call being prepared: (root parameter, GPU address).
    cbv_cur: Vec<(u32, u64)>,
    // Where its records are.
    scratch: Option<ID3D12Resource>,
    table: (usize, u32),
    /// The place of the first call's record in the scratch buffer.
    first: u64,
    /// The places of the calls, one each.
    ats: Vec<u64>,
    // The user data.
    /// (root parameter, dwords) of each block the head set.
    layout: Vec<(u32, u32)>,
    /// The values of all calls, one call after the other.
    values: Vec<u32>,
    /// Per block, the dwords that differ between calls (bit n: dword n; a
    /// root signature holds 64 dwords).
    vary: Vec<u64>,
    calls: u32,
    // The call being prepared.
    next_vary: Vec<u64>,
    capturing: bool,
    cur_layout: Vec<(u32, u32)>,
    cur: Vec<u32>,
    cur_at: u64,
    /// The host state of the depth target the head asked for, and one a
    /// later call asked for that is another.
    depth: u32,
    late_depth: Option<u32>,
}

/// The root arguments the commands of a run set: per block, each stretch of
/// dwords that differ (bits of `vary`), (root parameter, first dword,
/// dwords). Only the dwords that differ are set: a command has room for few.
pub(crate) fn ranges(layout: &[(u32, u32)], vary: &[u64]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    for (&(param, dwords), &mask) in layout.iter().zip(vary) {
        let mut d = 0;
        while d < dwords.min(64) {
            if mask >> d & 1 == 0 {
                d += 1;
                continue;
            }
            let first = d;
            while d < dwords.min(64) && mask >> d & 1 == 1 {
                d += 1;
            }
            out.push((param, first, d - first));
        }
    }
    out
}

/// The dwords of those ranges.
fn width(ranges: &[(u32, u32, u32)]) -> u32 {
    ranges.iter().map(|r| r.2).sum()
}

/// What `vary` (per block, the dwords that differ from the head's `head`) becomes with `call` in the
/// run, in `out`.
fn varying_into(layout: &[(u32, u32)], head: &[u32], vary: &[u64], call: &[u32], out: &mut Vec<u64>) {
    out.clear();
    out.extend_from_slice(vary);
    let mut at = 0usize;
    for (b, &(_, dwords)) in layout.iter().enumerate() {
        for d in 0..dwords.min(64) as usize {
            if head[at + d] != call[at + d] {
                out[b] |= 1 << d;
            }
        }
        at += dwords as usize;
    }
}

/// [`varying_into`] in a new vector.
#[cfg(test)]
pub(crate) fn varying(layout: &[(u32, u32)], head: &[u32], vary: &[u64], call: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(vary.len());
    varying_into(layout, head, vary, call, &mut out);
    out
}

/// The dwords of the ranges `vary` makes.
fn varying_width(vary: &[u64]) -> u32 {
    vary.iter().map(|m| m.count_ones()).sum()
}

/// The words a command of a run puts in front of its record: the dwords of
/// `ranges` out of `call`'s blocks (laid out as `layout`).
pub(crate) fn command_words(layout: &[(u32, u32)], call: &[u32], ranges: &[(u32, u32, u32)]) -> Vec<u32> {
    let mut words = Vec::with_capacity(width(ranges) as usize);
    let mut at = 0usize;
    for &(param, dwords) in layout {
        for &(_, first, count) in ranges.iter().filter(|r| r.0 == param) {
            words.extend_from_slice(&call[at + first as usize..at + (first + count) as usize]);
        }
        at += dwords as usize;
    }
    words
}

/// The words a command can put before a record of `kind`: a place is
/// [`SLOT`] bytes.
fn room(kind: u32) -> u32 {
    (SLOT / 4).saturating_sub(batch::words(kind).unwrap_or(SLOT / 4))
}

impl Run {
    /// The block layout of one call's values.
    fn total(&self) -> usize {
        self.layout.iter().map(|b| b.1 as usize).sum()
    }

    /// A run with no call yet: `left` more calls come of what the stream planned.
    fn new(left: u32, (kind, stride): (u32, u32), (compute, pso): (bool, usize), root: ID3D12RootSignature, key: Vec<u64>, views: bool) -> Run {
        Run {
            left,
            kind,
            stride,
            compute,
            pso,
            root,
            key,
            views,
            cbv: false,
            cbv_params: Vec::new(),
            cbv_values: Vec::new(),
            cbv_vary: 0,
            cbv_cur: Vec::new(),
            scratch: None,
            table: (0, 0),
            first: 0,
            ats: Vec::new(),
            layout: Vec::new(),
            values: Vec::new(),
            vary: Vec::new(),
            calls: 0,
            next_vary: Vec::new(),
            capturing: true,
            cur_layout: Vec::new(),
            cur: Vec::new(),
            cur_at: 0,
            depth: 0,
            late_depth: None,
        }
    }

    /// A run of the same kind and pipeline whose head is the call being
    /// prepared.
    fn successor(&self, left: u32) -> Run {
        let mut next = Run::new(
            left,
            (self.kind, self.stride),
            (self.compute, self.pso),
            self.root.clone(),
            self.key.clone(),
            self.views,
        );
        next.cbv = self.cbv;
        next
    }
}

/// The command signature of a run of `kind` whose commands set `args` (root parameter, first dword, dwords; dwords 0: the
/// root CBV of the parameter) of the root signature `root` and then execute: a command is a place of the batch's
/// scratch buffer.
fn signature(root: &ID3D12RootSignature, kind: u32, args: &[(u32, u32, u32)]) -> Option<ID3D12CommandSignature> {
    type Key = (usize, u32, Vec<(u32, u32, u32)>);
    // (A refusal is kept too, as `None`: the device is not asked again for it every run of every frame.)
    static MADE: std::sync::Mutex<Vec<(Key, ID3D12RootSignature, Option<ID3D12CommandSignature>)>> = std::sync::Mutex::new(Vec::new());
    let key: Key = (root.as_raw() as usize, kind, args.to_vec());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, s)) = made.iter().find(|(k, ..)| *k == key) {
        return s.clone();
    }
    let signature = make_signature_args(&crate::host::host()?.device, root, kind, args);
    // (Kept with the root signature it was made with.)
    made.push((key, root.clone(), signature.clone()));
    signature
}

/// Set when the device refused a command signature that sets a root CBV: runs are no longer made to fold CBVs for the rest
/// of the process (`State::fold_step`), and the one that was refused is run call by call (`State::fold_unfolded`).
static CBV_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`signature`] on `device`, with no root CBV.
#[cfg(test)]
pub(crate) fn make_signature(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    kind: u32,
    ranges: &[(u32, u32, u32)],
) -> Option<ID3D12CommandSignature> {
    make_signature_args(device, root, kind, ranges)
}

/// [`signature`] on `device`, with the reason it was refused.
pub(crate) fn make_signature_why(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    kind: u32,
    args: &[(u32, u32, u32)],
) -> windows::core::Result<ID3D12CommandSignature> {
    let mut arguments: Vec<D3D12_INDIRECT_ARGUMENT_DESC> = args
        .iter()
        .map(|&(param, first, count)| {
            if count == 0 {
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 { RootParameterIndex: param },
                    },
                }
            } else {
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                            RootParameterIndex: param,
                            DestOffsetIn32BitValues: first,
                            Num32BitValuesToSet: count,
                        },
                    },
                }
            }
        })
        .collect();
    arguments.push(D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32), ..Default::default() });
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: SLOT,
        NumArgumentDescs: arguments.len() as u32,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of arguments that live through the call, and a live root signature
    // (none is needed where the commands set no root arguments).
    unsafe {
        device.CreateCommandSignature(&desc, if args.is_empty() { None } else { Some(root) }, &mut made)?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// [`make_signature_why`] that says why it was refused, once.
pub(crate) fn make_signature_args(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    kind: u32,
    args: &[(u32, u32, u32)],
) -> Option<ID3D12CommandSignature> {
    match make_signature_why(device, root, kind, args) {
        Ok(made) => Some(made),
        Err(e) => {
            once!(error = %e, kind, "host command signature of folded executions refused");
            if args.iter().any(|a| a.2 == 0) {
                CBV_REFUSED.store(true, Relaxed);
            }
            None
        }
    }
}

/// Whether the executions of pipeline `p` may be folded: draws or mesh
/// dispatches whose shaders store to no buffer and read no title memory by
/// address, so that nothing the commands do depends on what an earlier
/// one wrote.
pub(super) fn eligible(p: &HostPipeline, kind: u32) -> bool {
    const DISPATCH: u32 = 2;
    kind != DISPATCH
        && !p.compute
        && p.stages.iter().all(|s| {
            let t = s.translated();
            !t.stores && !t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
        })
}

impl State {
    /// The stream says `n` executions come that may be one run.
    pub(crate) fn fold_begin(&mut self, n: u32) {
        self.fold = Mode::Planned(n.min(MOST));
    }

    /// The run of the stream is over: made, if one is open.
    pub(crate) fn fold_end(&mut self, list: &HostList) {
        if let Mode::On(run) = std::mem::take(&mut self.fold) {
            self.fold_make(list, *run);
        }
        self.fold = Mode::Off;
    }

    /// The title's root views a run needs the same (the descriptor tables
    /// of the host's root signature that hold them cannot change in a run),
    /// in the order of the stages; and, unless `views` (the run folds
    /// them), the root SRVs the shaders read through the view heap, which
    /// are dwords of the user data and could differ. Not the root CBVs when
    /// `cbv` (the run's commands set them: `VICTORY_FOLD_CBV`).
    fn fold_views<'a>(&'a self, p: &'a HostPipeline, views: bool, cbv: bool) -> impl Iterator<Item = u64> + 'a {
        self.fold_view_kinds(p, views, cbv).map(|(_, address)| address)
    }

    /// [`State::fold_views`] with what each is: 0 a root CBV, 1 a root SRV, 2 a root UAV, 3 an SRV read through the
    /// view heap.
    fn fold_view_kinds<'a>(&'a self, p: &'a HostPipeline, views: bool, cbv: bool) -> impl Iterator<Item = (u8, u64)> + 'a {
        let roots = self.roots_ref(p.compute);
        let address = move |slot: u8| match roots.get(usize::from(slot)) {
            Some(&Root::View(address)) => address,
            _ => 0,
        };
        let tables = p
            .stages
            .iter()
            .flat_map(move |s| {
                let cbvs = s.root_cbvs.iter().filter(move |_| !cbv).map(|v| (0u8, v));
                let srvs = s.root_srvs.iter().map(|v| (1u8, v));
                let uavs = s.root_uavs.iter().map(|v| (2u8, v));
                cbvs.chain(srvs).chain(uavs)
            })
            .map(move |(kind, &(slot, _))| (kind, address(slot)));
        let indexed = p
            .stages
            .iter()
            .filter(move |_| !views)
            .flat_map(|s| indexed_slots(s.translated()))
            .map(move |slot| (3u8, address(slot)));
        tables.chain(indexed)
    }

    /// A run ended because the views of the call (`p`'s) are not the run's: counted by what differs ([`COUNTS`]).
    fn fold_ended_by(&self, p: &HostPipeline, run: &Run) {
        let now: Vec<(u8, u64)> = self.fold_view_kinds(p, run.views, run.cbv).collect();
        if now.len() != run.key.len() || run.pso != p.pso.as_raw() as usize {
            COUNTS[9].fetch_add(1, Relaxed);
            return;
        }
        let mut seen = [false; 3];
        for (&(kind, address), &was) in now.iter().zip(&run.key) {
            if address != was {
                // (A root SRV read through the view heap counts with the SRVs.)
                seen[if kind == 3 { 1 } else { usize::from(kind) }] = true;
            }
        }
        for (k, seen) in seen.iter().enumerate() {
            if *seen {
                COUNTS[10 + k].fetch_add(1, Relaxed);
            }
        }
    }

    /// An execution that may fold arrives (`kind`, the title's `stride`,
    /// pipeline `p`): whether this is one that is (the head of) a run, and
    /// whether the call is to be prepared as a call of one. A run is ended
    /// here by a call that cannot join it.
    pub(super) fn fold_step(&mut self, list: &HostList, p: &HostPipeline, (kind, stride): (u32, u32), can: bool) -> bool {
        let mut left = match std::mem::take(&mut self.fold) {
            Mode::Off => return false,
            Mode::Planned(n) => n,
            Mode::On(run) => {
                // The batch the records of the run are in: it takes another
                // job, and no other pass came in between.
                let batched = self.batch.as_ref().is_some_and(|b| {
                    run.scratch.as_ref().is_some_and(|s| s.as_raw() == b.scratch.as_raw()) && b.table.room() > 0
                }) && list.used(BATCH_USE);
                let views_same = self.fold_views(p, run.views, run.cbv).eq(run.key.iter().copied());
                let same = run.left > 0
                    && can
                    && batched
                    && run.pso == p.pso.as_raw() as usize
                    && run.kind == kind
                    && run.stride == stride
                    && views_same
                    && self.host_pipeline == run.pso
                    && self.host_roots[usize::from(run.compute)] == run.root.as_raw() as usize;
                if same {
                    let mut run = run;
                    run.left -= 1;
                    run.capturing = true;
                    run.cur_layout.clear();
                    run.cur.clear();
                    run.cbv_cur.clear();
                    self.fold = Mode::On(run);
                    return true;
                }
                COUNTS[3].fetch_add(1, Relaxed);
                if run.pso != p.pso.as_raw() as usize {
                    COUNTS[15].fetch_add(1, Relaxed);
                }
                if !views_same {
                    COUNTS[8].fetch_add(1, Relaxed);
                    self.fold_ended_by(p, &run);
                }
                let left = run.left;
                self.fold_make(list, *run);
                left
            }
        };
        // A run begins here, if it can.
        if left < 2 || !can || batches() == 0 {
            left = 0;
        }
        if left == 0 {
            self.fold = Mode::Off;
            return false;
        }
        // (Read once, here: the run keeps what it began with.)
        let views = views_on();
        let cbv = !p.compute && cbv_on() && !CBV_REFUSED.load(Relaxed);
        let mut run = Run::new(
            left - 1,
            (kind, stride),
            (p.compute, p.pso.as_raw() as usize),
            p.root.clone(),
            self.fold_views(p, views, cbv).collect(),
            views,
        );
        run.cbv = cbv;
        run.ats.reserve(8);
        self.fold = Mode::On(Box::new(run));
        true
    }

    /// The call's record has its place (`at`) in `scratch` (of the batch):
    /// whether it is where the run needs it, one place after the last.
    /// If not, the run ends and the call begins the next.
    pub(super) fn fold_placed(&mut self, list: &HostList, scratch: &ID3D12Resource, at: u64) -> bool {
        let table = self.batch.as_ref().map_or((0, 0), |b| b.table.memory());
        let Mode::On(run) = &mut self.fold else { return false };
        let fits = run.scratch.as_ref().is_none_or(|s| {
            s.as_raw() == scratch.as_raw() && at == run.first + u64::from(run.calls) * u64::from(SLOT) && run.table == table
        });
        if fits {
            if run.scratch.is_none() {
                run.scratch = Some(scratch.clone());
                run.table = table;
                run.first = at;
            }
            run.cur_at = at;
            return true;
        }
        COUNTS[4].fetch_add(1, Relaxed);
        let Mode::On(mut old) = std::mem::take(&mut self.fold) else { return false };
        let mut next = old.successor(old.left);
        // The call is the head of the next run: `bind` ran as for a call after the head, so its user data and root CBVs
        // are in the old run's notes and not on the host list. The next run takes them (`fold_judge` makes them its
        // head's), and the list is given them after the run that ended, as for a call that ends a run by its shape.
        next.cur_layout = std::mem::take(&mut old.cur_layout);
        next.cur = std::mem::take(&mut old.cur);
        next.cbv_cur = std::mem::take(&mut old.cbv_cur);
        let compute = old.compute;
        self.fold_make(list, *old);
        let cbvs = next.cbv_cur.clone();
        let (layout, values) = (next.cur_layout.clone(), next.cur.clone());
        next.scratch = Some(scratch.clone());
        next.table = table;
        next.first = at;
        next.cur_at = at;
        self.fold = Mode::On(Box::new(next));
        self.fold_told(&list.list, compute, &layout, &values, &cbvs);
        true
    }

    /// `bind` sets the user data of a stage (`param`, `values`): noted for
    /// the call being prepared, and whether the host list is not to be told
    /// (a call after the head: the commands of the run set what differs).
    pub(super) fn fold_note(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        let Mode::On(run) = &mut self.fold else { return false };
        if !run.capturing || run.compute != compute {
            return false;
        }
        run.cur_layout.push((param, values.len() as u32));
        run.cur.extend_from_slice(values);
        run.calls > 0
    }

    /// `bind` is about to set the root CBV of root parameter `param` to the GPU address `gpu` (`VICTORY_FOLD_CBV`):
    /// noted for the call being prepared, and whether the host list is not to be told (a call after the head of a
    /// run that folds CBVs: the commands of the run set the addresses that differ, and the ones that do not are the
    /// head's, which the list holds).
    pub(super) fn fold_cbv(&mut self, compute: bool, param: u32, gpu: u64) -> bool {
        let Mode::On(run) = &mut self.fold else { return false };
        if !run.cbv || !run.capturing || run.compute != compute {
            return false;
        }
        run.cbv_cur.push((param, gpu));
        run.calls > 0
    }

    /// `prepare_for` is about to move the depth target to `state`: whether
    /// that waits, because the run holds draws that need another state
    /// (ended here, and moved after it).
    pub(super) fn fold_depth(&mut self, state: u32) -> bool {
        let Mode::On(run) = &mut self.fold else { return false };
        if !run.capturing {
            return false;
        }
        if run.calls == 0 {
            run.depth = state;
            false
        } else if run.depth != state {
            run.late_depth = Some(state);
            true
        } else {
            false
        }
    }

    /// The call was prepared (`ran`: it can run): it joins the run or ends it.
    pub(super) fn fold_after(&mut self, list: &HostList, ran: bool) {
        let Some((run, late)) = self.fold_judge(ran) else { return };
        // This call ends the run, and is the head of the next: what it
        // needed that the host list did not get is told now.
        self.fold_make(list, *run);
        if let Some(state) = late {
            crate::list::ensure_state(list, self.depth as This, state);
        }
        self.fold_tell(&list.list);
    }

    /// [`State::fold_after`] without the host list: the call joins the run (`None`), or ends it and begins the next, which
    /// holds the call (the run that ended and the state the depth target is to be moved to after it).
    fn fold_judge(&mut self, ran: bool) -> Option<(Box<Run>, Option<u32>)> {
        let Mode::On(mut run) = std::mem::take(&mut self.fold) else { return None };
        run.capturing = false;
        if !ran {
            // A head that did not run is no run; a call after it that did not run is not in it.
            self.fold = if run.calls == 0 { Mode::Planned(run.left) } else { Mode::On(run) };
            return None;
        }
        if run.calls == 0 {
            run.layout = std::mem::take(&mut run.cur_layout);
            run.values = std::mem::take(&mut run.cur);
            run.vary = vec![0; run.layout.len()];
            run.cbv_params = run.cbv_cur.iter().map(|c| c.0).collect();
            run.cbv_values = run.cbv_cur.iter().map(|c| c.1).collect();
            run.cbv_cur.clear();
            run.cbv_vary = 0;
            run.ats.push(run.cur_at);
            run.calls = 1;
            self.fold = Mode::On(run);
            return None;
        }
        // (A root signature holds 64 dwords: the masks of what differs are 64 bits. A call that sets other root CBVs
        // than the head did, or more than a run keeps, is of another shape.)
        let cbv_shape = !run.cbv
            || (run.cbv_cur.len() == run.cbv_params.len()
                && run.cbv_cur.len() <= MOST_CBVS
                && run.cbv_cur.iter().zip(&run.cbv_params).all(|(c, &param)| c.0 == param));
        let shape = run.cur_layout == run.layout && run.layout.iter().all(|b| b.1 <= 64) && cbv_shape;
        let mut next_cbv = run.cbv_vary;
        if shape {
            let total = run.total();
            let mut next = std::mem::take(&mut run.next_vary);
            varying_into(&run.layout, &run.values[..total], &run.vary, &run.cur, &mut next);
            run.next_vary = next;
            for (i, c) in run.cbv_cur.iter().enumerate() {
                if c.1 != run.cbv_values[i] {
                    next_cbv |= 1 << i;
                }
            }
        }
        let host_same = self.host_pipeline == run.pso && self.host_roots[usize::from(run.compute)] == run.root.as_raw() as usize;
        let why = if run.late_depth.is_some() {
            6
        } else if !shape {
            7
        } else if varying_width(&run.next_vary) + 2 * next_cbv.count_ones() > room(run.kind) {
            5
        } else if !host_same {
            3
        } else {
            0
        };
        if why == 0 {
            std::mem::swap(&mut run.vary, &mut run.next_vary);
            let cur = std::mem::take(&mut run.cur);
            run.values.extend_from_slice(&cur);
            run.cur = cur;
            run.cbv_vary = next_cbv;
            let cbvs = std::mem::take(&mut run.cbv_cur);
            run.cbv_values.extend(cbvs.iter().map(|c| c.1));
            run.ats.push(run.cur_at);
            run.calls += 1;
            self.fold = Mode::On(run);
            return None;
        }
        COUNTS[why].fetch_add(1, Relaxed);
        let late = run.late_depth;
        let mut next = run.successor(run.left);
        next.layout = std::mem::take(&mut run.cur_layout);
        next.values = std::mem::take(&mut run.cur);
        next.vary = vec![0; next.layout.len()];
        let cbvs = std::mem::take(&mut run.cbv_cur);
        next.cbv_params = cbvs.iter().map(|c| c.0).collect();
        next.cbv_values = cbvs.iter().map(|c| c.1).collect();
        next.ats.push(run.cur_at);
        next.scratch = run.scratch.clone();
        next.table = run.table;
        next.first = run.cur_at;
        next.calls = 1;
        next.capturing = false;
        next.depth = late.unwrap_or(run.depth);
        self.fold = Mode::On(Box::new(next));
        Some((run, late))
    }

    /// The call that ended a run (the head of the one now open) did not set its user data on the host list: sets it, after
    /// the run that ended. The list then holds these dwords, and the filter is told (`root_changed`): the next call that
    /// asks for the dwords of the call before (a material that comes back after another) must set them again.
    fn fold_tell(&mut self, l: &ID3D12GraphicsCommandList) {
        let Mode::On(run) = &mut self.fold else { return };
        let (layout, values, compute) = (std::mem::take(&mut run.layout), std::mem::take(&mut run.values), run.compute);
        // (The root CBVs of the head, which `bind` did not set either.)
        let cbvs: Vec<(u32, u64)> = run.cbv_params.iter().copied().zip(run.cbv_values.iter().copied()).collect();
        self.fold_told(l, compute, &layout, &values, &cbvs);
        if let Mode::On(run) = &mut self.fold {
            run.layout = layout;
            run.values = values;
        }
    }

    /// Sets the user data `layout` of `values` and the root CBVs `cbvs` (root parameter, address) on the host list, and
    /// tells the filter: what the list holds is what the filter's record says (a CBV too, as `root_changed` records it).
    fn fold_told(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, layout: &[(u32, u32)], values: &[u32], cbvs: &[(u32, u64)]) {
        self.fold_set(l, layout, values, compute);
        for &(param, gpu) in cbvs {
            // SAFETY: an open list; the root parameter is a root CBV of the run's root signature, the address one `bind`
            // got from `root_view` for the call.
            unsafe { l.SetGraphicsRootConstantBufferView(param, gpu) };
            self.root_told_view(compute, param, gpu);
        }
        let mut at = 0usize;
        for &(param, dwords) in layout {
            self.root_told(compute, param, &values[at..at + dwords as usize]);
            at += dwords as usize;
        }
    }

    /// Sets the user data blocks `layout` of `values` on the host list.
    fn fold_set(&self, l: &ID3D12GraphicsCommandList, layout: &[(u32, u32)], values: &[u32], compute: bool) {
        let mut at = 0usize;
        for &(param, dwords) in layout {
            let block = &values[at..at + dwords as usize];
            // SAFETY: an open list; the block covers the parameter's dwords.
            unsafe {
                if compute {
                    l.SetComputeRoot32BitConstants(param, dwords, block.as_ptr().cast(), 0);
                } else {
                    l.SetGraphicsRoot32BitConstants(param, dwords, block.as_ptr().cast(), 0);
                }
            }
            at += dwords as usize;
        }
    }

    /// A run whose command signature the device refused ([`CBV_REFUSED`] if it sets a root CBV), executed call by call: the
    /// user data and the root CBVs of each call are set on the host list, and its record is the one `prefix` dwords into
    /// its command, with the bare signature of the title's execution.
    fn fold_unfolded(&mut self, list: &HostList, run: &Run, scratch: &ID3D12Resource, prefix: u32) {
        let Some(bare) = host_signature(run.kind, run.stride) else { return };
        let (total, held) = (run.total(), run.cbv_params.len());
        let mesh = run.kind == 10;
        if mesh {
            self.mesh_scissor(list, true);
        }
        for (k, &at) in run.ats.iter().enumerate() {
            self.fold_set(&list.list, &run.layout, &run.values[k * total..(k + 1) * total], run.compute);
            for (i, &param) in run.cbv_params.iter().enumerate() {
                // SAFETY: an open list; the root parameter is a root CBV of the run's root signature, the address one
                // `bind` got from `root_view` for the call.
                unsafe { list.list.SetGraphicsRootConstantBufferView(param, run.cbv_values[k * held + i]) };
            }
            // SAFETY: an open list with the pipeline and root signature of the run; the record is in the scratch buffer.
            unsafe { list.list.ExecuteIndirect(&bare, 1, scratch, at + 4 * u64::from(prefix), None::<&ID3D12Resource>, 0) };
            list.drew();
        }
        if mesh {
            self.mesh_scissor(list, false);
        }
        self.forget_roots();
    }

    /// Makes the run: its commands' root arguments are put in the table
    /// the batch's pass reads, and one `ExecuteIndirect` runs them all.
    fn fold_make(&mut self, list: &HostList, run: Run) {
        let n = run.calls;
        let Some(scratch) = run.scratch.clone().filter(|_| n > 0) else { return };
        // A run of one is the execution it always was.
        let single = n == 1;
        let ranges = if single { Vec::new() } else { ranges(&run.layout, &run.vary) };
        // The root CBVs whose address differs between the calls: their addresses are set by the commands, among the
        // constants and by root parameter (`fold_args`).
        let cbvs = if single { Vec::new() } else { cbv_varying(&run.cbv_params, run.cbv_vary) };
        let args = if cbvs.is_empty() { ranges.clone() } else { fold_args(&ranges, &cbvs) };
        let sig = if single {
            host_signature(run.kind, run.stride)
        } else {
            signature(&run.root, run.kind, &args)
        };
        if single && sig.is_none() {
            return;
        }
        if !single {
            let total = run.total();
            let held = run.cbv_params.len();
            for (k, &at) in run.ats.iter().enumerate() {
                let call = &run.values[k * total..(k + 1) * total];
                let words = if cbvs.is_empty() {
                    command_words(&run.layout, call, &ranges)
                } else {
                    ordered_words(&run.layout, call, &run.cbv_params, &run.cbv_values[k * held..(k + 1) * held], &args)
                };
                // SAFETY: the table of the pass the records are in, live
                // until the list is reset, which the pass has not run.
                unsafe { batch::fold_words(run.table.0, run.table.1, at, &words) };
            }
            COUNTS[0].fetch_add(1, Relaxed);
            COUNTS[1].fetch_add(u64::from(n), Relaxed);
            COUNTS[2].fetch_add((u64::from(width(&ranges)) + 2 * cbvs.len() as u64) * u64::from(n), Relaxed);
            if !cbvs.is_empty() {
                COUNTS[13].fetch_add(1, Relaxed);
                COUNTS[14].fetch_add(cbvs.len() as u64 * u64::from(n), Relaxed);
            }
        }
        let Some(sig) = sig else {
            // The device refused the signature: the calls are executed one by one, each with its own arguments
            // (their draws are never dropped), from the records the commands hold after their arguments.
            self.fold_unfolded(list, &run, &scratch, width(&ranges) + 2 * cbvs.len() as u32);
            return;
        };
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("indirect kind {} max {n} folded at {:#x}", run.kind, run.first));
        let mesh = run.kind == 10;
        if mesh {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with the pipeline, root signature and what the
        // shaders read set by the calls; the scratch buffer is readable as
        // arguments, and the table's commands are in it.
        unsafe { list.list.ExecuteIndirect(&sig, n, &scratch, run.first, None::<&ID3D12Resource>, 0) };
        list.drew();
        if mesh {
            self.mesh_scissor(list, false);
        }
        if !single {
            // What the commands set is no longer what the host list holds.
            self.forget_roots();
        }
    }
}

/// What a test needs to play a stream of executions through the state of a draw (the user data filter, the runs) on a
/// list of its own: the host list is a plain command list, and the executions are recorded by the test.
#[cfg(test)]
pub(crate) mod seam {
    use std::sync::atomic::Ordering;

    use super::*;

    /// The user data filter on (`VICTORY_STATE_FILTER=1`) for one test: the tests that set it run one at a time.
    pub(crate) struct Filter(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl Filter {
        pub(crate) fn on() -> Filter {
            let one = super::super::state_filter_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            super::super::TEST_STATE_FILTER.store(1, Ordering::Relaxed);
            Filter(one)
        }
    }

    impl Drop for Filter {
        fn drop(&mut self) {
            super::super::TEST_STATE_FILTER.store(u8::MAX, Ordering::Relaxed);
        }
    }

    /// The executions of one compute pipeline with one block of user data in root parameter 0 (a dispatch: the run
    /// logic is that of the draws, whose records and places the test does not need).
    pub(crate) struct Stream {
        state: State,
        root: ID3D12RootSignature,
    }

    impl Stream {
        const PSO: usize = 1;

        /// The host list has `root` and the pipeline set.
        pub(crate) fn new(root: &ID3D12RootSignature) -> Stream {
            let mut state = State::default();
            state.host_pipeline = Self::PSO;
            state.host_roots[1] = root.as_raw() as usize;
            Stream { state, root: root.clone() }
        }

        /// The stream says `n` executions come that may be one run.
        pub(crate) fn plan(&mut self, n: u32) {
            self.state.fold_begin(n);
        }

        /// An execution of the plan arrives with the user data `values`: it is prepared as `State::dispatch` does, and
        /// joins the run or ends it, in which case `execute` records the execution of the run that ended (the host
        /// list then holds what the head of that run set), before the list is given the dwords of this call.
        pub(crate) fn call(&mut self, l: &ID3D12GraphicsCommandList, values: &[u32], execute: &mut dyn FnMut()) {
            match std::mem::take(&mut self.state.fold) {
                Mode::Off => {}
                Mode::Planned(n) => {
                    let run = Run::new(n - 1, (2, 32), (true, Self::PSO), self.root.clone(), Vec::new(), false);
                    self.state.fold = Mode::On(Box::new(run));
                }
                Mode::On(mut run) => {
                    run.left -= 1;
                    run.capturing = true;
                    run.cur_layout.clear();
                    run.cur.clear();
                    self.state.fold = Mode::On(run);
                }
            }
            self.state.set_user_data(l, true, 0, values);
            if let Mode::On(run) = &mut self.state.fold {
                run.cur_at = u64::from(run.calls) * u64::from(SLOT);
            }
            if let Some((run, late)) = self.state.fold_judge(true) {
                assert_eq!((run.calls, late), (1, None), "the runs of this stream are of one");
                execute();
                self.state.fold_tell(l);
            }
        }

        /// The stream's run is over (`State::fold_end`): `execute` records its execution.
        pub(crate) fn end(&mut self, execute: &mut dyn FnMut()) {
            if let Mode::On(run) = std::mem::take(&mut self.state.fold) {
                assert_eq!(run.calls, 1, "the runs of this stream are of one");
                execute();
            }
            self.state.fold = Mode::Off;
        }

        /// An execution that is not folded: its user data is set as `bind` sets it.
        pub(crate) fn plain(&mut self, l: &ID3D12GraphicsCommandList, values: &[u32]) {
            self.state.set_user_data(l, true, 0, values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a command sets is what the title's calls set: the ranges cover the dwords that differ, the head's values stand for the
    /// rest, and every call's words are where its dwords were.
    #[test]
    fn commands_set_what_the_calls_set() {
        let layout = [(3u32, 6u32), (5, 4)];
        // Random-looking calls: a few dwords differ per call.
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for round in 0..300 {
            let calls = 2 + next() as usize % 20;
            let head: Vec<u32> = (0..10).map(|_| next()).collect();
            let mut values = head.clone();
            let mut vary = vec![0u64; layout.len()];
            let differing = [[round % 7 % 6, (round * 3) % 6], [(round * 5) % 4, 9]];
            for _ in 1..calls {
                let mut call = head.clone();
                for (b, d) in differing.iter().enumerate() {
                    for &dword in d.iter().filter(|&&d| d < layout[b].1) {
                        if next() % 3 != 0 {
                            call[(if b == 0 { 0 } else { 6 }) + dword as usize] = next();
                        }
                    }
                }
                vary = varying(&layout, &head, &vary, &call);
                values.extend_from_slice(&call);
            }
            let ranges = ranges(&layout, &vary);
            // Applied to what the head left on the host list, the words of each command give the call.
            for k in 0..calls {
                let call = &values[k * 10..(k + 1) * 10];
                let words = command_words(&layout, call, &ranges);
                assert_eq!(words.len() as u32, width(&ranges));
                let mut held = head.clone();
                let mut w = words.iter();
                let mut at = 0usize;
                for &(param, dwords) in &layout {
                    for &(_, first, count) in ranges.iter().filter(|r| r.0 == param) {
                        for d in first..first + count {
                            held[at + d as usize] = *w.next().unwrap();
                        }
                    }
                    at += dwords as usize;
                }
                assert_eq!(held, call, "round {round} call {k}: ranges {ranges:?}");
            }
            // Nothing differs outside the ranges.
            for k in 0..calls {
                let mut at = 0usize;
                for (b, &(_, dwords)) in layout.iter().enumerate() {
                    for d in 0..dwords {
                        let inside = vary[b] >> d & 1 == 1;
                        assert!(inside || values[k * 10 + at + d as usize] == head[at + d as usize], "round {round}");
                    }
                    at += dwords as usize;
                }
            }
        }
    }

    /// A run with nothing that differs sets nothing; one dword that differs
    /// is one range; stretches of dwords that differ are one range each,
    /// and two blocks that differ are two.
    #[test]
    fn ranges_are_the_dwords_that_differ() {
        let layout = [(2u32, 8u32), (4, 3)];
        assert!(ranges(&layout, &[0, 0]).is_empty());
        assert_eq!(ranges(&layout, &[1 << 3, 0]), [(2, 3, 1)]);
        assert_eq!(ranges(&layout, &[0b11_1110, 0b111]), [(2, 1, 5), (4, 0, 3)]);
        assert_eq!(width(&ranges(&layout, &[0b11_1110, 0b111])), 8);
        // A dword that does not differ between two that do is not set (the room of a command is small): the
        // index of a view in the heap, far from the constants that differ with it.
        let far = ranges(&layout, &[0b1000_0110, 0b101]);
        assert_eq!(far, [(2, 1, 2), (2, 7, 1), (4, 0, 1), (4, 2, 1)]);
        assert_eq!(width(&far), 5);
        assert_eq!(varying_width(&[0b1000_0110, 0b101]), width(&far));
        // Bits past the dwords of a block are not dwords.
        assert!(ranges(&layout, &[1 << 9, 1 << 4]).is_empty());
    }

    /// The dwords that differ from the head are the bits, whichever call they differ in.
    #[test]
    fn varying_marks_the_dwords_that_differ_from_the_head() {
        let layout = [(0u32, 3u32), (1, 2)];
        let head = [1u32, 2, 3, 4, 5];
        let first = varying(&layout, &head, &[0, 0], &[1, 9, 3, 4, 5]);
        assert_eq!(first, [0b010, 0]);
        let second = varying(&layout, &head, &first, &[1, 2, 3, 4, 6]);
        assert_eq!(second, [0b010, 0b10]);
        // A call that is the head again marks nothing, and what was marked stays.
        assert_eq!(varying(&layout, &head, &second, &head), second);
        assert_eq!(ranges(&layout, &second), [(0, 1, 1), (1, 1, 1)]);
    }

    /// The words of a command are those of its arguments in the order of its signature: root constants and root CBVs by
    /// root parameter, two dwords for an address (low first), and a run with no CBV is the old command.
    #[test]
    fn root_cbv_addresses_are_two_dwords_each_among_the_constants_by_root_parameter() {
        let layout = [(0u32, 2u32), (3, 2)];
        let ranges = ranges(&layout, &[0b01, 0b10]);
        assert_eq!(ranges, [(0, 0, 1), (3, 1, 1)]);
        // No CBV: the ranges as they are, and their words the old way.
        assert_eq!(fold_args(&ranges, &[]), ranges);
        let call = [7u32, 8, 9, 10];
        let cbv_params = [2u32, 4];
        let cbv_call = [0x1_0000_0100u64, 0x2_0000_0200];
        assert_eq!(ordered_words(&layout, &call, &cbv_params, &cbv_call, &ranges), command_words(&layout, &call, &ranges));
        // A CBV between the blocks (parameter 2) and one after (4): by root parameter.
        let args = fold_args(&ranges, &[2, 4]);
        assert_eq!(args, [(0, 0, 1), (2, 0, 0), (3, 1, 1), (4, 0, 0)]);
        assert_eq!(ordered_words(&layout, &call, &cbv_params, &cbv_call, &args), [7, 0x100, 0x1, 10, 0x200, 0x2]);
        // Only the second CBV differs.
        let args = fold_args(&ranges, &cbv_varying(&cbv_params, 0b10));
        assert_eq!(ordered_words(&layout, &call, &cbv_params, &cbv_call, &args), [7, 10, 0x200, 0x2]);
        assert_eq!(cbv_varying(&[4, 5, 9], 0b110), [5, 9]);
        assert!(cbv_varying(&[4, 5, 9], 0).is_empty());
        // Three addresses and seven constants fill a mesh command's room, and are one too many for a draw's.
        assert!(6 + 7 <= room(10));
        assert!(6 + 7 > room(0));
    }

    /// A command holds the root arguments and the record in its place.
    #[test]
    fn a_command_is_a_place() {
        for (kind, most) in [(0u32, 12u32), (1, 11), (2, 13), (10, 13)] {
            assert_eq!(room(kind), most, "kind {kind}");
        }
        assert_eq!(room(3), 0, "a kind that is not known has no room");
    }
}

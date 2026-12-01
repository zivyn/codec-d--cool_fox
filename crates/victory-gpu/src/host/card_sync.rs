//! The card's copies: the clock, the list that brings them up to date (`card_before`) and the plan's end.

use super::*;

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    pub(super) fn picked_found(&self, differs: &[u32]) {
        // Copies with big ranges declared as the pieces found written (`crate::wide`): every piece the compare found
        // changed, in a range declared or in one only looked at, is noted. (A piece found where it was only looked at
        // is one the declaration left out: said, and declared from here on.)
        if crate::wide::known() {
            let mut notes = crate::wide::notes();
            for r in self.ranges.iter().filter(|r| r.compared) {
                for p in (0..r.span.pieces).filter(|&p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d))) {
                    let (lo, hi) = r.shadow.card_piece(&r.span, p);
                    notes.found(&r.shadow, lo, hi, r.wide);
                }
            }
        }
        for r in self.ranges.iter().filter(|r| r.picked && !r.wide) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                // (Without the picked views, what is looked at is what `VICTORY_PRECISE_VIEWS` left undeclared.)
                if crate::picked::on() {
                    crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
                } else {
                    crate::host::precise::dropped_written(&r.shadow, r.shadow.card_piece(&r.span, p).0);
                }
            }
        }
    }

    /// Verification mode (`VICTORY_GPU_RO_CHECK=1`): warns if a piece the
    /// compare found changed on the card lies in title memory the title
    /// asked for with read-only GPU page protection (the ranges
    /// `VICTORY_GPU_RO_SKIP` leaves out of what shaders are declared to write).
    pub(super) fn check_gpu_ro(&self, differs: &[u32]) {
        if !crate::shadow::gpu_ro_check() {
            return;
        }
        static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        for r in self.ranges.iter().filter(|r| !r.picked && r.compared) {
            let (base, shadow_len) = r.shadow.span();
            for p in 0..r.span.pieces {
                if !differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                let at = base + lo as u64;
                let len = (hi - lo) as u64;
                if crate::shadow::overlaps_gpu_readonly(at, len) {
                    let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        tracing::warn!(
                            hit = n,
                            piece = format_args!("{at:#x}..{:#x}", at + len),
                            declared = format_args!("{:#x}..{:#x}", r.declared.0, r.declared.1),
                            shadow = format_args!("{base:#x}+{shadow_len:#x}"),
                            "VICTORY_GPU_RO_CHECK: GPU compare saw changed bytes inside a GPU-read-only region"
                        );
                    }
                }
            }
        }
    }
}

/// The copies on the card of the blocks landings gave to the copies that are not to take them again from title memory
/// (`crate::shadow::prop`), first in the list that brings the copies in the card's memory up to date: what the earlier lists'
/// shaders wrote is waited for, each copy promotes its two buffers from the common state, and they are put back in it
/// before the sends that follow, as the copies of the steps on the card are ([`card_steps`]).
///
/// # Safety
/// An open list of ours, which the card's buffers of the copies start in the common state in.
unsafe fn record_given(list: &ID3D12GraphicsCommandList, given: &[crate::shadow::prop::Given], reads: Option<&propcheck::Reads>) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    // (In passes: a buffer is never the source of one copy and the destination of another within one barrier call, which
    // would name it in two states: `crate::shadow::prop::passes`, REVIEW79 S2.1. One pass in all but a freak case.)
    let pairs: Vec<(usize, usize)> = given.iter().map(|g| (g.src.buffer.as_raw() as usize, g.dst.buffer.as_raw() as usize)).collect();
    for pass in crate::shadow::prop::passes(&pairs) {
        let mut back = Vec::new();
        let (mut sources, mut dests): (Vec<*mut std::ffi::c_void>, Vec<*mut std::ffi::c_void>) = (Vec::new(), Vec::new());
        for &i in &pass {
            let g = &given[i];
            let (src, dst) = (g.src.buffer.as_raw(), g.dst.buffer.as_raw());
            if !sources.contains(&src) {
                sources.push(src);
                back.push(transition(&g.src.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, common));
            }
            if !dests.contains(&dst) {
                dests.push(dst);
                back.push(transition(&g.dst.buffer, D3D12_RESOURCE_STATE_COPY_DEST, common));
            }
        }
        // SAFETY: the caller's; live buffers (the plan holds the copies), and the ranges lie in them (`prop::Move`: inside both
        // copies). The buffers are in the common state when this list begins, as the sends that follow in it need them to be: the
        // sync list is the first of its call to touch them, and what a call leaves a hashed copy in is moved back to the common
        // state before the next call (`send::leave`, the steps).
        unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                },
            }]);
            crate::drvcall::count(crate::drvcall::K::CopyBuffer, pass.len() as u64);
            for &i in &pass {
                let g = &given[i];
                list.CopyBufferRegion(&g.dst.buffer, g.at, &g.src.buffer, g.src_at, g.len);
            }
            crate::drvcall::count(crate::drvcall::K::BarrierCall, 2);
            crate::drvcall::count(crate::drvcall::K::Barrier, 1 + back.len() as u64);
            list.ResourceBarrier(&back);
            // (`VICTORY_PROP_READBACK=1`: the card's bytes of a sample of the pairs, read now that the copies are done and the
            // buffers are back in the common state.)
            if let Some(reads) = reads {
                for &i in &pass {
                    // SAFETY: the caller's; the reads hold the copies.
                    unsafe { reads.record(list, i) };
                }
            }
        }
    }
}

impl Host {
    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    pub(super) fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        if crate::crit::on() {
            static CRIT_WATCH: std::sync::Once = std::sync::Once::new();
            CRIT_WATCH.call_once(|| {
                if let Err(e) =
                    std::thread::Builder::new().name("victory-crit-card".into()).spawn(move || crit_watch(clock))
                {
                    tracing::warn!(error = %e, "no thread for the critical-path trace's card stamps (VICTORY_CRIT)");
                }
            });
            crate::crit::card_sent(state.0);
        }
        CARD_IDLE.store(false, Ordering::Relaxed);
        // SAFETY: our queue and the clock's fence. (sendq: the sender's own call, or behind the caller's barrier)
        let _ = unsafe {
            let _called = crate::drvcall::time(crate::drvcall::K::Signal);
            self.queue.Signal(&clock.fence, state.0)
        };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    pub(super) fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                sync_c: Vec::new(),
                check_c: Vec::new(),
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                fetched_trim: crate::lean::Trim::new(),
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    /// `fold` (`VICTORY_SYNC_FOLD`): the list that brings the copies up to date is not sent from here but given back in the
    /// plan, to go first in the call of the submission's own lists (only for a submission sent ahead on the host's queue,
    /// that crosses no copy queue: the plan is made without it otherwise).
    pub(super) fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        fold: bool,
        route: &mut Option<lanes::Route>,
        after_take: &mut dyn FnMut(bool),
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let mut looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // (What `crate::wide` leaves undeclared of narrowed ranges is cut to what this submission does not declare of the
        // copy: it is looked at whether the copy has a declared range here or not.)
        let plain = looked.len();
        looked.extend(picked.wide.iter().filter(|w| w.0.carded()));
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        // (Read once: how this submission looks at the copies' twins.)
        let lean = lean_card();
        // (The split of this call's wall, `pipe::step`: each lap is counted for the step that ended.)
        let entered = std::time::Instant::now();
        let mut lap_at = entered;
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        pipe::lap(pipe::step::LOCK, &mut lap_at);
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        // The landed blocks the landings gave to copies on the card (`VICTORY_LAND_PROPAGATE`): taken out BEFORE the sends
        // are, under the order's lock, and recorded first in the list below: a refresh that takes a block after this sends
        // its bytes after the copy, and one that took it before has dropped the copy ([`crate::shadow::prop`]).
        // (Not before the work the list is made with is known to be there, and the order lock is held: whatever is taken from the
        // queue below is recorded or the call fails; a pair taken and then lost would leave its twin stamped current without its bytes,
        // REVIEW79 S1.2. The work is made at the first `card_ready` and never given back.)
        if CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            return None;
        }
        let given = crate::shadow::prop::drain();
        // (`VICTORY_PROP_READBACK=1`: a sample of the pairs, with the source's CPU bytes as they are now.)
        let reads = propcheck::prepare(self, &given);
        let (mut dirty, mut recorded) = crate::shadow::card_dirty(sent_as);
        // (The copies are in the plan, which keeps them until the submission has run, and the route knows what they touch. The
        // source of a pair is booked as written, as the destination is: the list moves it between states, which no reader of it on
        // the other queue may overlap. Only with `VICTORY_LAND_PROPAGATE_SRC_READ=1` is it booked as read: REVIEW85 S2-1.)
        let only_read = crate::shadow::prop::book(&mut dirty, &given, crate::shadow::prop::src_read());
        gathering.end();
        pipe::lap(pipe::step::DIRTY, &mut lap_at);
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        let stamps = self.pass_slot();
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        pipe::lap(pipe::step::TWINS, &mut lap_at);
        let mut used: Vec<(u8, Prelude)> = Vec::new();
        let mut looks = None;
        // (`VICTORY_CARD_GAPS=1`: when the CPU was in the call that sends the sync list.)
        #[cfg(feature = "diagnostics")]
        let mut sync_call = (0u64, 0u64);
        // On the compute queue the lists we add are of the compute type, and what the plan touches is told to the route.
        let compute = route.as_ref().is_some_and(|r| r.compute());
        if let Some(route) = route.as_mut() {
            route.card(&dirty, &declared, &looked, &only_read);
        }
        pipe::lap(pipe::step::ROUTE, &mut lap_at);
        // The bytes as they are now, whatever later submissions put there.
        let taking_span = crate::timeline::span("copies in the card's memory: taken");
        recorded.resize_with(dirty.len(), Vec::new);
        // (`VICTORY_CARD_BEFORE_PIPE`: the copying of a take is begun on threads and joined below, after the list is recorded;
        // not where what the take writes is read by checks.)
        let piped = pipe::on() && !upcheck::on() && crate::inplace::zero_level() == 0;
        let taken = if send::own() { send::take(self, &dirty, recorded, piped) } else { None };
        let (own, mut taking) = taken.map_or((None, None), |(own, taking)| (Some(own), taking));
        taking_span.end();
        pipe::lap(pipe::step::TAKE, &mut lap_at);
        // What the card is sent is out of the copies: the next submission's
        // refreshes may begin ([`prefetch`]). Not if the list below copies
        // the CPU side itself, when the card runs it (no own copies): the
        // refreshes would change what it reads.
        let offer = prefetch::may_offer(own.is_some(), dirty.is_empty());
        if taking.is_none() {
            after_take(offer);
            pipe::lap(pipe::step::AFTER, &mut lap_at);
        }
        // The sync list goes with the submission's own lists if it can: its bytes are from upload memory (nothing crosses on
        // a copy queue, which the call would have to wait for first), on the host's queue.
        let folding = fold && !compute && own.as_ref().is_some_and(|own| !own.staged());
        let mut folded: Option<ID3D12CommandList> = None;
        if !dirty.is_empty() {
            let pooled = if compute { work.sync_c.pop() } else { work.sync.pop() };
            let Some(sync) = pooled.or_else(|| self.make_prelude_of(compute)) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            pipe::SPLIT[pipe::step::LISTS].fetch_add(1, Ordering::Relaxed);
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    #[cfg(feature = "diagnostics")]
                    let mut lap = std::time::Instant::now();
                    let alloc = crate::drvcall::time(crate::drvcall::K::AllocReset);
                    allocator.Reset()?;
                    drop(alloc);
                    let reset = crate::drvcall::time(crate::drvcall::K::ListReset);
                    list.Reset(allocator, None)?;
                    drop(reset);
                    #[cfg(feature = "diagnostics")]
                    sync_lap(0, &mut lap);
                    self.pass_stamp(list, stamps, 0);
                    if !given.is_empty() {
                        record_given(list, &given, reads.as_ref());
                    }
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        own.record(self, list, &dirty, stamps, folding, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)));
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() {
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        crate::shadow::zero_observe(shadow, ranges);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        crate::drvcall::count(crate::drvcall::K::BarrierCall, 1);
                        crate::drvcall::count(crate::drvcall::K::Barrier, sent.len() as u64);
                        list.ResourceBarrier(&sent);
                    }
                    self.pass_stamp(list, stamps, 1);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for (shadow, ranges) in &dirty {
                        let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        let joins = rehash_runs() || own.is_some();
                        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            // (In order: the next of the same piece, of the
                            // tens of thousands there are, says nothing.)
                            let mut runs: Vec<crate::shadow::CardSpan> = Vec::new();
                            for run in ranges.iter().map(|&(a, b)| shadow.card_run(a, b)) {
                                match runs.last_mut() {
                                    Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                    _ => runs.push(run),
                                }
                            }
                            runs
                        };
                        // The same pieces in fewer passes (`rehash_runs`).
                        let runs = if joins { crate::shadow::joined_piece_runs(runs) } else { runs };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in runs {
                            card_pass(list, &run, size as u32, 0, 0);
                        }
                    }
                    self.pass_stamp(list, stamps, 2);
                    #[cfg(feature = "diagnostics")]
                    sync_lap(1, &mut lap);
                    pipe::lap(pipe::step::RECORD, &mut lap_at);
                    // The bytes of the take are all in the memory before the list is closed (so before it can go to the queue),
                    // and the next submission's refreshes begin only after that: the order of `pipe::order`.
                    if let Some(taking) = taking.take() {
                        taking.finish();
                        pipe::lap(pipe::step::JOIN, &mut lap_at);
                        after_take(offer);
                        pipe::lap(pipe::step::AFTER, &mut lap_at);
                    }
                    {
                        let _close = crate::drvcall::time(crate::drvcall::K::Close);
                        list.Close()?;
                    }
                    pipe::lap(pipe::step::RECORD, &mut lap_at);
                    #[cfg(feature = "diagnostics")]
                    sync_lap(2, &mut lap);
                    if folding {
                        // (Sent with the submission's lists: `sent_as` is on the queue when that call is.)
                        folded = Some(list.cast()?);
                        return Ok(());
                    }
                    // Behind the copy of the sends over the bus, if it is
                    // on the copy queue (`VICTORY_SEND_COPYQ`).
                    // (Behind what the other queue must have done first, and behind the sends the ordered thread was given.)
                    sendq::barrier();
                    if let Some(route) = route.as_mut() {
                        route.waits(self);
                    }
                    let queue = route.as_ref().map_or(&self.queue, |r| r.queue(self));
                    #[cfg(feature = "diagnostics")]
                    let entered = if spans::gaps_on() { crate::timeline::ticks() } else { 0 };
                    if let Some(own) = &own {
                        own.wait(queue)?;
                    }
                    {
                        crate::drvcall::count(crate::drvcall::K::ExecuteLists, 1);
                        let _called = crate::drvcall::time(crate::drvcall::K::Execute);
                        let list: Option<ID3D12CommandList> = Some(list.cast()?);
                        // (The count of sends on the queue takes this one's number in the step that puts it there.)
                        super::landing::with_send(&ON_QUEUE, sent_as, || queue.ExecuteCommandLists(&[list]));
                    }
                    pipe::lap(pipe::step::EXECUTE, &mut lap_at);
                    #[cfg(feature = "diagnostics")]
                    {
                        sync_lap(3, &mut lap);
                        SYNC_LIST[4].fetch_add(1, Ordering::Relaxed);
                        if entered != 0 {
                            sync_call = (entered, crate::timeline::ticks());
                        }
                    }
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((if compute { 2 } else { 0 }, sync));
        }
        // (A take whose copying was begun and not joined above: there was no list to record. Never with the code above, which
        // begins only a take that has dirty ranges; the join is not left to the drop of `taking`.)
        if let Some(taking) = taking.take() {
            taking.finish();
            pipe::lap(pipe::step::JOIN, &mut lap_at);
            after_take(offer);
            pipe::lap(pipe::step::AFTER, &mut lap_at);
        }
        // (It borrows the dirty ranges, which the plan takes below.)
        drop(taking);
        drop(order);
        #[cfg(feature = "diagnostics")]
        let crosses = own.as_ref().is_some_and(send::Own::crosses_on_copy_queue);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            reads,
            sends: own.map(send::Own::memory),
            sync: folded,
            stamps,
            #[cfg(feature = "diagnostics")]
            sync_call: (sync_call.0, sync_call.1, crosses),
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = if lean { shadow.has_before() } else { shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) };
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    picked: false,
                    wide: false,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        for (i, (shadow, from, len)) in looked.into_iter().enumerate() {
            let twin = if lean { shadow.has_before() } else { shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) };
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                    wide: i >= plain,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        crate::echo::pieces(plan.ranges.iter().filter(|r| r.compared).map(|r| (r.shadow.id(), r.span.first, r.span.pieces, r.shadow.span().1)));
        if plan.ranges.iter().any(|r| r.compared) {
            let pooled = if compute { work.check_c.pop() } else { work.check.pop() };
            let Some(check) = pooled.or_else(|| self.make_prelude_of(compute)) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    let alloc = crate::drvcall::time(crate::drvcall::K::AllocReset);
                    allocator.Reset()?;
                    drop(alloc);
                    let reset = crate::drvcall::time(crate::drvcall::K::ListReset);
                    list.Reset(allocator, None)?;
                    drop(reset);
                    crate::host::ours::drain(crate::host::ours::Site::Compare);
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    self.pass_stamp(list, stamps, 3);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        card_pass(list, &r.span, size as u32, r.at, if flown && !r.picked { 2 } else { 1 });
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    self.pass_stamp(list, stamps, 4);
                    {
                        let _close = crate::drvcall::time(crate::drvcall::K::Close);
                        list.Close()?;
                    }
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((if compute { 3 } else { 1 }, check));
        }
        work.out += 1;
        pipe::lap(pipe::step::PLAN, &mut lap_at);
        pipe::SPLIT[pipe::step::CALLS].fetch_add(1, Ordering::Relaxed);
        pipe::SPLIT[pipe::step::ALL].fetch_add(entered.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    pub(super) fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(super) fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(reads) = plan.reads {
            reads.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        self.pass_read(plan.stamps);
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (kind, list) in plan.lists {
            match kind {
                0 => work.sync.push(list),
                1 => work.check.push(list),
                2 => work.sync_c.push(list),
                _ => work.check_c.push(list),
            }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }
}

/// `VICTORY_CRIT`: the thread that stamps when the card finished each send. It waits for the oldest send not yet found
/// done, and when the clock's fence has reached it says so for every send up to the fence's value (they were done
/// before it looked). At the highest priority: a late wake is a late stamp.
fn crit_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    // SAFETY: this thread's own priority.
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadPriority(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST,
        )
    };
    loop {
        let first = crate::crit::first_pending();
        // SAFETY: the clock's fence and this thread's event.
        let completed = unsafe {
            if clock.fence.GetCompletedValue() < first && clock.fence.SetEventOnCompletion(first, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
            clock.fence.GetCompletedValue()
        };
        let now = crate::crit::ticks();
        if completed < first {
            // (The fence did not get there: a lost device, or an event that could not be set. Not a tight loop.)
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        crate::crit::sends_done(completed, now);
    }
}

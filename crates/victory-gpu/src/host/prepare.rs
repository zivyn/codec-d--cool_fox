//! The stages of a submission: the late and own sends, the settling of flights, `Host::submit` and the report for a removed device.

use super::*;

/// How many milliseconds after the last sweep a submission behind flights stops everything to make another
/// (`VICTORY_SWEEP_FORCE_MS`, 1500 if not set; live in the A/B). With the present sent ahead there is always something in the
/// air, so the sweep of memory nothing names any more is made by settling every flight first: the lane stands for the card
/// to finish what it was given (a wait of 30 to 100 ms), then does the sweep (40 to 80 ms in the world, run G35-1) with
/// nothing queued, and the card stands idle through it. Once a second and a half that is ~3 ms of every frame; a longer
/// time makes it rarer, and a sweep made when nothing is in the air anyway (the `!behind` branch, at most once a second) is
/// not delayed by it. Memory is let go of later by as much (`VICTORY_SWEEP=0` still keeps everything).
fn sweep_force_ms() -> u64 {
    crate::ab::live_value!("VICTORY_SWEEP_FORCE_MS", u64, force_of)
}

/// [`sweep_force_ms`] as the text of the variable says (none: 1500; at least 100).
fn force_of(text: Option<&str>) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1500).max(100)
}

/// When (`now_ms`) the sweep that lets idle host objects go last ran.
static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the sweep is due: a submission behind flights, with the present sent ahead ([`late_free_present`]), settles them
/// for it once in [`sweep_force_ms`] (nothing else brings a moment with nothing in the air).
pub(super) fn sweep_due() -> bool {
    // (With the sweep made by a thread of its own nothing is settled for it: stage A is not declined for it either.)
    !sweep_aside::on() && now_ms() > SWEPT.load(Ordering::Relaxed) + sweep_force_ms()
}

thread_local! {
    /// Where the last submission that was waited for on this thread spent its time, in microseconds: before the plan
    /// (the submission lock, flights settled, the sweep), the preparation (steps, refreshes, snapshots), the call of
    /// `ExecuteCommandLists`, the card (from the end of the preparation to the fence: it holds the call), and the
    /// whole call up to its copy back. Set at the end of such a submission; a bake's line says it (`draw::Parts`), so
    /// a slow `submit_and_wait` can be told apart into the CPU's part and the card's copy.
    static SYNC_SPLIT: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
    /// Whether the last submission on this thread was waited for to the end: the wait ran and the fence reached the
    /// submission's number (so the card is done with every list in it and with what they read). False at the start of
    /// every submission, and left false by one that returned early or whose wait did not run ("host submission not
    /// waited for").
    static SYNC_WAITED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `VICTORY_BAKE_NOWAIT`: this thread allows the next submission that is waited for to leave its fence unwaited
    /// when that is safe ([`no_wait_ok`]); the caller of such a submission then waits for the number itself
    /// ([`Host::wait_number`]) before it resets the lists.
    static NO_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The number of the last submission on this thread that was sent and signalled but not waited for ([`NO_WAIT`]);
    /// 0: none (the submission was waited for, or returned early).
    static SYNC_ORDERED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Lets the next submission waited for on this thread leave its fence unwaited if it may ([`no_wait_ok`]).
pub(super) fn allow_no_wait(on: bool) {
    NO_WAIT.set(on);
}

/// [`SYNC_ORDERED`] of the last submission on this thread.
pub(super) fn last_sync_ordered() -> u64 {
    SYNC_ORDERED.get()
}

/// Whether a submission that is waited for may leave its wait out ([`NO_WAIT`]), which is the case only when nothing
/// the wait is there for could be lost: the submission's lists are sent to the host's own queue behind everything
/// sent before it (`sendq::barrier`), no second queue exists that a list could run on beside it (the compute queue of
/// `VICTORY_ASYNC_COMPUTE=2`), the lists only copy into textures (no shader write to give back to title memory, no
/// copy in the card's memory to fetch, no read-back, no value to write when the card is done). What is left to do after
/// the card's wait is then the bookkeeping of numbers (`FINISHED`, the burying), which a later submission that is
/// waited for does for this one too: its number is higher.
fn no_wait_ok(runs: &[&HostList], routed: bool, declared_none: bool, card_none: bool) -> bool {
    NO_WAIT.get()
        && !routed
        && declared_none
        && card_none
        && !super::lanes::lists_compute()
        && runs.iter().all(|list| {
            let deferred = list.deferred();
            deferred.writes.is_empty() && deferred.backs.is_empty() && deferred.texture_backs.is_empty()
        })
}

/// [`SYNC_WAITED`] of the last submission on this thread.
pub(super) fn last_sync_waited() -> bool {
    SYNC_WAITED.get()
}

/// [`SYNC_SPLIT`] of the last submission waited for on this thread.
pub(super) fn last_sync_split() -> [u64; 5] {
    SYNC_SPLIT.get()
}

thread_local! {
    /// The event this thread waits for fence numbers with ([`Host::wait_number`]): not the host's, which belongs to
    /// whoever holds the submission lock.
    static OWN_EVENT: std::cell::Cell<Option<HANDLE>> = const { std::cell::Cell::new(None) };
}

impl Host {
    /// Waits, on this thread's own event and without the submission lock, until the host's fence has reached `number`
    /// (a submission that was sent and not waited for, [`last_sync_ordered`]). False if the device went away or no event
    /// could be made: the caller then must not reset what the card may still read.
    pub(crate) fn wait_number(&self, number: u64) -> bool {
        // SAFETY: plain queries and waits on our fence and an event this thread made.
        unsafe {
            if self.fence.GetCompletedValue() >= number {
                return true;
            }
            let event = match OWN_EVENT.get() {
                Some(event) => event,
                None => match CreateEventW(None, false, false, None) {
                    Ok(event) => {
                        OWN_EVENT.set(Some(event));
                        event
                    }
                    Err(_) => return false,
                },
            };
            while self.fence.GetCompletedValue() < number {
                if self.fence.SetEventOnCompletion(number, event).is_err() {
                    return false;
                }
                WaitForSingleObject(event, 1000);
                if self.device.GetDeviceRemovedReason().is_err() {
                    return false;
                }
            }
            true
        }
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        let _phase = crate::crit::phase(crate::crit::p::EXEC);
        late_threads();
        // The thread of stage A is done with the submission before any decision is made about it (and the one that
        // asks and refreshes the entry after it: every copy is the lane's again).
        front::join();
        front2::join_for(&order.iter().map(|&i| std::ptr::from_ref::<HostList>(lists[i].host()) as usize).collect::<Vec<usize>>());
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    let ahead = crate::queue::take_ahead();
                    // (Nothing is offered to the thread of stage A while the first half is sent: the line's first entry
                    // is not what comes next, the second half is.)
                    let half = front::split_pending();
                    self.execute_parts(lists, order, &first);
                    drop(half);
                    crate::queue::restore_ahead(ahead);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        if let Some(cut) = blocked_cut(&lists, &order, parts) {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let (first, second) = parts_around(parts, cut);
                    let ahead = crate::queue::take_ahead();
                    let half = front::split_pending();
                    self.execute_parts(lists, order, &first);
                    drop(half);
                    crate::queue::restore_ahead(ahead);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    pub(super) fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let Some((mut submitted, mut sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let mut phase = crate::crit::phase(crate::crit::p::NOTE);
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let most = {
            let mut line = line();
            let pending = sent.pending.take();
            let Line { line: items, written, lists: flying, target, pending: registered, pending_copies, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            if let Some(pending) = pending {
                pending.done(registered, pending_copies);
            }
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        phase.next(crate::crit::p::LAND);
        if land_aside() && HELPER_UP.load(Ordering::Acquire) {
            // The thread that settles flights gives the landed lists back, as it does when it is asked to look
            // at what is in the air: it resets nearly all of them already (1,025 of 1,263 in a timeline).
            line().poke = true;
            LINE_MOVED.notify_one();
        } else {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    pub(super) fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, mut sent)) = self.submit_with(&[list], &[], true, !super::present_aside::skip_round()) else {
            return 0;
        };
        let number = sent.number;
        let _phase = crate::crit::phase(crate::crit::p::NOTE);
        {
            let mut line = line();
            let pending = sent.pending.take();
            let Line { line: items, written, lists: flying, target, pending: registered, pending_copies, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            if let Some(pending) = pending {
                pending.done(registered, pending_copies);
            }
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    pub(super) fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let _phase = crate::crit::phase(crate::crit::p::SETTLE);
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.rebuild_written(std::iter::empty());
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            waits::note(waits::Wait::CardFence, waiting.elapsed().as_nanos() as u64);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value, _) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    pub(super) fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
        asking: &mut Option<crate::watch::Standing>,
        mut pass: Option<&mut onepass::Pass>,
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                ask_for_submission(ranges, asking);
                stale = stale_of(runs, pass.as_deref_mut());
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        ask_for_submission(ranges, asking);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    pub(super) fn submit<'a>(&'a self, runs: &[&HostList], parts: &[usize], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        self.submit_with(runs, parts, late, true)
    }

    /// [`Host::submit`]; `heaps` false: no round of the heaps' records is waited for (the present's own copy list, which reads
    /// none of what the title copied into placed heaps: `VICTORY_PRESENT_THREAD` bit 2).
    pub(super) fn submit_with<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        heaps: bool,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        let entry = std::time::Instant::now();
        // (What a reader of the last submission's numbers finds if this one returns early is nothing, not another's.)
        SYNC_SPLIT.set([0; 5]);
        SYNC_WAITED.set(false);
        SYNC_ORDERED.set(0);
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        // (A submission that is waited for takes its number after the one stage A prepared has taken its own: it gets
        // the lock when stage A is not asked for.)
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut phase = crate::crit::phase(crate::crit::p::LOCK);
        let lock = || {
            waits::acquire(
                waits::Wait::SubmitLock,
                waits::Who::Relay,
                || self.submitted.try_lock().ok(),
                || self.submitted.lock().unwrap_or_else(|e| e.into_inner()),
            )
        };
        let mut submitted = if late { lock() } else { front::lock_quiet(lock) };
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            let id = run.take_upscale();
            if id != 0 {
                crate::streamline::submitted(id);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        // The refreshes of this submission begun while the one before was sent
        // are over before anything is asked or refreshed here, and so is
        // everything stage A did of it (`VICTORY_STAGE_A_STEPS`): its asking, its
        // refreshes and its steps, which are not done again.
        let mut staged = if late {
            // (The thread of stage A first: what it offered to the thread of the refreshes, beside its steps
            // [`relax::deep`], is offered while it works, and is there to be waited for after it is done.)
            front::join();
            front2::join_for(&runs.iter().map(|&run| std::ptr::from_ref::<HostList>(run) as usize).collect::<Vec<usize>>());
            prefetch::join();
            front::take(runs, parts)
        } else {
            None
        };
        let staged_number = staged.as_ref().map(front::Front::number);
        let was_working = working(true);
        submitting(1, runs.len());
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // The write watch asked about what the lists refresh, on a thread of ours, while this one plans the steps it gives
        // to the card, waits and sweeps (`VICTORY_ASK_ASIDE`, on unless it is `0`, only with flights in the air: with none there is nothing to
        // go beside). What the planning adds to the lists is asked after; a wait for flights, which lands title memory,
        // makes the asking be made again after it (`flights_waited`).
        let mut aside: Option<askaside::Offered> = None;
        let mut aside_ranges: Vec<(usize, usize)> = Vec::new();
        let mut flights_waited = false;
        // The steps of the lists looked through once, for what to ask, what flights may write, what is refreshed in front
        // and the steps themselves (`VICTORY_ONE_PASS=1`, with `VICTORY_LEAN_STEPS`): read once for the submission.
        let mut pass: Option<scratch::Lean<onepass::Pass>> = (onepass::on() && lean_steps()).then(|| scratch::Lean::of(&onepass::PASS, true));
        if askaside::wanted(late, staged_number.is_some(), flying) {
            let ranges = match pass.as_mut() {
                Some(pass) => {
                    pass.add(runs);
                    let all = pass.lists();
                    pass.asks(0..all)
                }
                None => ask_spans(runs, lean_steps()),
            };
            if !ranges.is_empty() {
                aside = askaside::begin_since(ranges.clone(), crate::queue::ask_stamp());
                if aside.is_some() {
                    aside_ranges = ranges;
                }
            }
        }
        stage.next("submit: steps given to the card");
        phase.next(crate::crit::p::PLAN);
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        // Which queue the submission goes to (`VICTORY_ASYNC_COMPUTE=2`): lists of the compute type to the compute queue,
        // the others to the host's; with it on everything is joined to the host's fence by the sequencer ([`lanes`]).
        let mut route = lanes::Route::begin(self, runs, *submitted + 1);
        if route.is_some() {
            // (The route's own calls on the host queue go behind the sends the ordered thread has been given.)
            sendq::barrier();
        }
        let on_compute = route.as_ref().is_some_and(|r| r.compute());
        // The steps given to the card: the thread of stage A planned them with the rest of the stage and the plan stands
        // (`VICTORY_STAGE_A_PLAN`: checked against the line, which must not have had a submission registered since), or they
        // are planned here.
        let planned = staged.as_mut().and_then(front::Front::take_plan);
        phase.next(crate::crit::p::PLAN_STEPS);
        let own = match planned {
            Some((taken, generation)) => {
                plan::check(generation);
                Some(taken)
            }
            None if late && staged_number.is_none() => self.card_steps(runs, on_compute),
            None => None,
        };
        phase.next(crate::crit::p::PLAN);
        if let (Some(route), Some(own)) = (route.as_mut(), own.as_ref()) {
            route.add_list(own.list());
        }
        // The next submission's refreshes of the copies this one does nothing to begin on the thread of
        // `prefetch` now, beside what this one does up to its snapshots (`VICTORY_STAGE_A=1`); they are over
        // at `join_early`, before anything of this submission's that the card sees.
        if late && staged_number.is_none() {
            prefetch::offer_early(runs, own.as_ref().map(|own| own.list()));
        }
        // A round of the heaps' records asked for as the submission came into
        // the line (`VICTORY_HEAPS_EARLY`), unless it has to wait for flights.
        let mut early = if late { crate::queue::heaps_round() } else { 0 };
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        phase.next(crate::crit::p::FLIGHTS);
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && staged_number.is_none()
            && let Some(why) = late_blocked(runs)
        {
            // What the flights land may be descriptors: a round after it.
            early = 0;
            flights_waited = true;
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        let heaps_synced = if !heaps {
            crate::descriptor::SyncedHeaps::none()
        } else if early > 0 {
            crate::descriptor::SyncedHeaps::asked(early)
        } else {
            crate::descriptor::begin_sync_heaps()
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        stage.next("submit: the sweep");
        phase.next(crate::crit::p::SWEEP);
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        if sweep_aside::on() {
            // By a thread of its own (`VICTORY_SWEEP_ASIDE`): the lane only says that a round is due, once a second; nothing is
            // settled for it and none of its work is done here (see `host/sweep_aside.rs`).
            if !behind && upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep_aside::kick();
        } else if sweep_slice::on() {
            // In slices (`VICTORY_SWEEP_SLICE`): a bit of the sweep at each submission, with flights in the air, and no settle;
            // what is let go of goes through `retire` (see `host/sweep_slice.rs`).
            if !behind && upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep_slice::step();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && sweep_due() && !(staged_number.is_some() && front::sweep_only_when_due()) {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep. (Not for a submission stage A prepared: its asking,
            // refreshes and steps read title memory under the flights in the air, and settling them now would land
            // theirs under what it did. Stage A declined every submission for the sweep before it was due
            // ([`front::Host::front_with`]); one that came due while it worked is left for the next submission, which
            // stage A declines.)
            flights_waited = true;
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        phase.next(crate::crit::p::GATHER);
        let this_submission = match staged_number {
            Some(number) => number,
            None => STARTED.fetch_add(1, Ordering::AcqRel) + 1,
        };
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        let before_us = started.duration_since(entry).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // What each of `lists` is (`VICTORY_CARD_SPANS=2`, [`spans::lap`]).
        #[cfg(feature = "diagnostics")]
        let mut kinds: Vec<u8> = Vec::with_capacity(2 * runs.len() + 3);
        // The same, which list it is among those seen ([`spans::label_of`]; 0 for ours).
        #[cfg(feature = "diagnostics")]
        let mut labels: Vec<u32> = Vec::with_capacity(2 * runs.len() + 3);
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::new(lean_steps());
        if let Some(staged) = staged {
            batch.placed = staged.into_placed();
        }
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // The asking of the write watch that stands for this submission
        // (`VICTORY_ASK_TOKENS=1`: one of several that may stand together).
        let mut asking: Option<crate::watch::Standing> = None;
        // The pass over the steps, in the order the lists go: with the asking begun beside the planning it has the title's
        // lists already, and the planning's own list goes in front of them; else it is made here (what was looked at
        // before the planning is let go).
        if let Some(pass) = pass.as_mut() {
            if aside.is_some() {
                if let Some(own) = &own {
                    pass.add_first(&own.list());
                }
            } else {
                scratch::Reset::reset(&mut **pass);
                pass.add(runs);
            }
        }
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if staged_number.is_some() {
            // (Asked, refreshed and stepped by the thread of stage A.)
        } else if crate::watch::once() {
            // (With `VICTORY_LEAN_STEPS` the thread's kept table: the ranges are what it holds at the end.)
            // Asked beside the planning (`VICTORY_ASK_ASIDE`): the title's lists were gathered then, and what is
            // gathered now is the planning's own list, which comes first among `runs`.
            let (ranges, own_ranges) = if aside.is_some() {
                let own_ranges = if own.is_some() {
                    match pass.as_mut() {
                        Some(pass) => pass.asks(0..1),
                        None => ask_spans(&runs[..1], batch.lean),
                    }
                } else {
                    Vec::new()
                };
                let mut ranges = std::mem::take(&mut aside_ranges);
                ranges.extend(own_ranges.iter().copied());
                (ranges, own_ranges)
            } else {
                let ranges = match pass.as_mut() {
                    Some(pass) => {
                        let all = pass.lists();
                        pass.asks(0..all)
                    }
                    None => ask_spans(runs, batch.lean),
                };
                (ranges, Vec::new())
            };
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            phase.next(crate::crit::p::ASK);
            match aside.take() {
                Some(offered) => {
                    // The asking made beside the planning is over (a drop of the holder waits for it).
                    offered.join();
                    if flights_waited {
                        // What flights landed since is title memory written: everything is asked again, as it was
                        // after any wait.
                        askaside::redone();
                        ask_for_submission(&ranges, &mut asking);
                    } else if !own_ranges.is_empty() {
                        askaside::more(own_ranges.len());
                        crate::watch::ask_more(&own_ranges);
                    }
                }
                // (The ticket the submission came into the line with: what a run of the write watch asked ahead after it
                // holds is not asked again, `VICTORY_ASK_AHEAD`.)
                None => ask_for_submission_since(&ranges, &mut asking, crate::queue::ask_stamp()),
            }
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            phase.next(crate::crit::p::STALE);
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { stale_of(runs, pass.as_deref_mut()) } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges, &mut asking, pass.as_deref_mut());
                settled += settling.elapsed();
            }
        } else if behind && !stale_of(runs, pass.as_deref_mut()).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        phase.next(crate::crit::p::AHEAD);
        // (The records of the pass go with what is ahead by number of copy: they are used together or not at all.)
        // (Not with stage A: its thread does the front refreshes.)
        // (`VICTORY_REFRESH_CHECK` looks at the steps by address, so it takes the front without the pass; with the lane deciding by copy
        // number it keeps the pass and looks at each refresh of the copies the lane left out instead: `dirtylane::check_left_out`.)
        let front_pass = staged_number.is_none() && pass.is_some() && refresh_front() && !refresh_sizing() && (!refresh_check() || crate::dirtylane::stage3());
        if staged_number.is_some() {
            // (Done by the thread of stage A.)
        } else if refresh_front() {
            match pass.as_mut() {
                Some(pass) if front_pass => batch.refresh_front_pass(pass, &parts),
                _ => batch.refresh_front(runs, &parts),
            }
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        // (`VICTORY_PREFILL_CHECK`: whole blocks of what the lane took early, against title memory.)
        crate::prefill::check();
        stage.next("submit: the lists' steps");
        phase.next(crate::crit::p::STEPS);
        // With the summaries of the lists' steps [`onepass`]: the steps the card's plan takes, for each list in order (a
        // cursor over them, not a look in a table for each fill and copy).
        let takes: Option<Vec<Vec<usize>>> = (front_pass && own.is_some()).then(|| own.as_ref().map(|own| own.by_list(runs)).unwrap_or_default());
        // What the lists' preludes ask of the drawing queue when the lists are of the compute type.
        let mut hand: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        // The lists' preludes folded into one list ahead of all of them (`VICTORY_PRELUDE_FOLD`): only for a submission sent
        // ahead and not routed to the compute queue (read once: the decision is for the whole submission).
        // The same, placed at as few places as the moves allow (`VICTORY_PRELUDE_STAB`; it wins over the fold).
        let mut stab = (late && route.is_none() && crate::ab::live_flag!("VICTORY_PRELUDE_STAB"))
            .then(folded::Stab::<D3D12_RESOURCE_BARRIER>::default);
        // The places in `lists` kept for the lists of moves of `stab`, recorded after the walk: the run, the place.
        let mut slots: Vec<(usize, usize)> = Vec::new();
        let mut fold = (stab.is_none() && late && route.is_none() && crate::ab::live_flag!("VICTORY_PRELUDE_FOLD"))
            .then(folded::Fold::<D3D12_RESOURCE_BARRIER>::default);
        for (n, list) in runs.iter().enumerate() {
            if staged_number.is_none() {
                let cursor = if front_pass { pass.as_ref().and_then(|pass| pass.cursor(n)) } else { None };
                match &takes {
                    Some(takes) => {
                        list.run_deferred(&mut batch, &air, onepass::taken_in_order(&takes[n]), cursor);
                    }
                    None => list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)), cursor),
                }
            }
            firsts.push(lists.len());
            let mut slot = false;
            let prelude = match (stab.as_mut(), fold.as_mut()) {
                (Some(stab), _) => match list.prelude_stabbing(n, &mut hand, stab) {
                    folded::Stabbed::List(prelude) => Some(prelude),
                    folded::Stabbed::Slot => {
                        slot = true;
                        None
                    }
                    folded::Stabbed::Nothing => None,
                },
                (None, Some(fold)) => match list.prelude_folding(n, &mut hand, fold) {
                    folded::Pre::List(prelude) => Some(prelude),
                    folded::Pre::Folded | folded::Pre::Nothing => None,
                },
                (None, None) => list.prelude(&mut hand),
            };
            if prelude.is_some() || slot {
                if slot {
                    slots.push((n, lists.len()));
                }
                // (A slot is `None` until the walk is over and the moves put into it are known.)
                lists.push(prelude);
                #[cfg(feature = "diagnostics")]
                {
                    kinds.push(spans::lap::PRELUDE);
                    labels.push(0);
                }
            }
            lists.push(list.list.cast().ok());
            #[cfg(feature = "diagnostics")]
            kinds.push(if n == 0 && own.is_some() {
                spans::lap::STEPS
            } else if list.is_compute() {
                spans::lap::TITLE_C
            } else {
                spans::lap::TITLE
            });
            #[cfg(feature = "diagnostics")]
            labels.push(if spans::laps_wanted() { list.with_pipeline_names(spans::label_of) } else { 0 });
        }
        // The lists of moves of the places `stab` chose, now that every move that reached back into them is in.
        if let Some(stab) = stab.as_ref() {
            for (&(n, at), (place, moves)) in slots.iter().zip(stab.boundaries()) {
                debug_assert_eq!(n, *place);
                match runs[n].fold_record(moves) {
                    Some(prelude) => lists[at] = Some(prelude),
                    None => fail(format_args!("no host list for a state prelude")),
                }
            }
        }
        // The moves the folded preludes made ahead, in the one list that goes first.
        if let Some(fold) = fold.as_ref()
            && let Some(donor) = fold.donor()
        {
            match runs[donor].fold_record(fold.ahead()) {
                Some(ahead) => {
                    #[cfg(feature = "diagnostics")]
                    folded::put_first_lapped(&mut lists, &mut firsts, &mut kinds, &mut labels, Some(ahead), spans::lap::PRELUDE);
                    #[cfg(not(feature = "diagnostics"))]
                    folded::put_first(&mut lists, &mut firsts, Some(ahead));
                }
                None => fail(format_args!("no host list for the folded state preludes")),
            }
        }
        if let Some(route) = route.as_mut() {
            route.hand(hand);
        }
        batch.fill();
        // (The holds the pass took on the copies are let go; what is ahead stays with the batch to its end.)
        drop(pass.take());
        stage.next("submit: the last refreshes");
        phase.next(crate::crit::p::FLUSH);
        batch.flush();
        match asking.take() {
            Some(standing) => crate::watch::end_standing(standing),
            None => crate::watch::ask_once_end(),
        }
        #[cfg(feature = "diagnostics")]
        split.part(2);
        stage.next("submit: snapshots");
        phase.next(crate::crit::p::SNAP);
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            if snap_aside() {
                crate::shadow::take_snapshots_aside();
            } else {
                crate::shadow::take_snapshots();
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: waiting for the refreshes begun before the steps");
        phase.next(crate::crit::p::EARLY);
        prefetch::join_early();
        stage.next("submit: copies in the card's memory");
        phase.next(crate::crit::p::CARD);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            // (Flights landed here write host copies: the snapshots given away are done first.)
            crate::shadow::snapshots_wait();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        phase.next(crate::crit::p::CARD_DECLARE);
        let mut picked = crate::picked::declare(runs);
        if precise::views() && precise::check() {
            // (What `VICTORY_PRECISE_VIEWS` left undeclared is only looked at: nothing lands, a change found is said.)
            picked.looked.extend(precise::dropped_of(runs));
        }
        if !picked.written.is_empty() {
            crate::shadow::snapshots_wait();
        }
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        // Of the big ranges declared as the pieces found written (`crate::wide`): the part of each copy's looked at in turn,
        // or with the check what the lists left out; cut to what this submission declares.
        if crate::wide::on() {
            picked.wide = if crate::wide::check() {
                crate::wide::rest(HostList::wide_rest_of(runs), &declared)
            } else {
                crate::wide::look(&declared)
            };
        }
        // What it declares written is in the line before the card is given
        // anything of it (`VICTORY_PENDING_FLIGHT=1`).
        phase.next(crate::crit::p::CARD_PENDING);
        let pending = (late && pending_flights()).then(|| {
            let back = crate::picked::with(declared.clone(), &picked.written);
            let mut ranges: Vec<(usize, usize)> = back.iter().flat_map(|(_, ranges)| ranges.iter().copied()).collect();
            for list in runs {
                ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            // (With what its flight will say of who writes what, and the card's copies of its own steps: stage A of the
            // next submission looks at them too, and plans its reads for the card from them.)
            let (reads_back, writes) = plan::backs_and_writes(runs);
            let copies = own.as_ref().map(|own| own.copied().collect::<Vec<_>>()).unwrap_or_default();
            PendingFlight::register_with(ranges, plan::pending_writers(&back, reads_back, writes, copies))
        });
        // The copies this submission still does something to after the card's
        // plan is made: its title buffer copies' places.
        // (The switch may change while the title runs, `VICTORY_AB`: read once, so that what is offered is what was excluded.)
        let early = prefetch::on();
        let excluding: Vec<usize> = if early {
            batch.placed.iter().map(|(shadow, ..)| std::sync::Arc::as_ptr(shadow) as usize).collect()
        } else {
            Vec::new()
        };
        // Stage A of the next submission by its own thread (`VICTORY_STAGE_A_STEPS`): it begins once this submission's
        // places are in the copies (what it writes into title memory and the copies must not be in this one's sends,
        // or under its places), so only here if there are none to wait for.
        let by_thread = early && front::on();
        let mut told: Option<bool> = None;
        let mut given = false;
        // The list that brings the copies up to date goes with the submission's own lists, in one call (`VICTORY_SYNC_FOLD`): for
        // a submission sent ahead on the host's queue.
        let sync_fold = late && route.is_none() && ecl::sync_fold();
        phase.next(crate::crit::p::CARD_BEFORE);
        let mut card = self.card_before(&declared, &picked, flown, sync_fold, &mut route, &mut |taken| {
            if told.is_none() {
                // (Told once, as it may not be offered later either.)
                told = Some(taken);
                if early && taken {
                    // (The copies it refreshes may be those of declared ranges' neighbours: the snapshots first.)
                    crate::shadow::snapshots_wait();
                    if !by_thread {
                        prefetch::offer(&excluding);
                    } else if excluding.is_empty() {
                        given = front::offer();
                    }
                }
            }
        });
        phase.next(crate::crit::p::CARD);
        // The snapshots given away are done before the copies the lists put into host copies are written, and
        // before the lists go anywhere (what it waits is still the snapshots' time of the frame line).
        #[cfg(feature = "diagnostics")]
        let snapshots_waited = std::time::Instant::now();
        crate::shadow::snapshots_wait();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots_waited.elapsed().as_micros() as u64);
        if told.is_none() && early && !by_thread {
            prefetch::offer(&excluding);
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        // (Not told: nothing was taken, as for the offer after the take.) Past the places, the copies are the next
        // submission's to refresh.
        if by_thread && !given && told.unwrap_or(true) && !front::offer() {
            prefetch::offer(&[]);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
            #[cfg(feature = "diagnostics")]
            {
                kinds.push(spans::lap::CHECK);
                labels.push(0);
            }
        }
        // The sync list, first in the call (before the one list of folded preludes too): the number of its send is on the
        // queue when the call is.
        let sync_as: Option<u64> = match card.as_mut().and_then(|c| c.sync.take().map(|sync| (sync, c.sent_as))) {
            Some((sync, number)) => {
                #[cfg(feature = "diagnostics")]
                folded::put_first_lapped(&mut lists, &mut firsts, &mut kinds, &mut labels, Some(sync), spans::lap::OTHER);
                #[cfg(not(feature = "diagnostics"))]
                folded::put_first(&mut lists, &mut firsts, Some(sync));
                Some(number)
            }
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        split.part(4);
        stage.next("submit: waiting for the heaps' records");
        phase.next(crate::crit::p::HEAPS);
        // A submission sent ahead may leave the wait to the card's queue (`VICTORY_HEAP_FENCE`): the records have to be made
        // before its lists run, not before this thread goes on. The sync submission waits here, as it always did.
        let heaps_gate = if late && crate::descriptor::fence_on() {
            heaps_synced.for_the_queue(&self.device)
        } else {
            waits::timed(waits::Wait::Heaps, || drop(heaps_synced));
            None
        };
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        phase.next(crate::crit::p::SEND);
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists).filter(|_| !on_compute) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            kinds.insert(0, spans::lap::OTHER);
            kinds.push(spans::lap::OTHER);
            labels.insert(0, 0);
            labels.push(0);
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            let mut stamped = false;
            #[cfg(feature = "diagnostics")]
            // (A compute-lane submission is stamped by lists of the compute type on the compute queue, in a ring of its own:
            // the two queues' stamps are read together for the overlap line; the drawing queue's are the card's working time.)
            let stamps = if on_compute {
                route.as_ref().and_then(|r| self.span_lists_compute(r.queue(self)))
            } else {
                self.span_lists()
            };
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = stamps {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                kinds.insert(0, spans::lap::FRONT);
                kinds.push(spans::lap::BEHIND);
                labels.insert(0, 0);
                labels.push(0);
                firsts.iter_mut().for_each(|first| *first += 1);
                stamped = !on_compute;
            }
            // A stamp behind each list (`VICTORY_CARD_SPANS=2`).
            #[cfg(feature = "diagnostics")]
            if !on_compute {
                self.lap_lists(&mut lists, &mut firsts, &kinds, &labels, &parts);
            }
            // (`VICTORY_ONE_CALL=1`: one call of `ExecuteCommandLists` for the whole submission, not one for each of the parts it
            // joins: the card cannot idle between two calls of one submission, and the queue is given less calls.)
            let cuts: Vec<usize> = if ecl::one_call() {
                // (`VICTORY_ECL_BATCH`, the census: the calls this saved, the parts joined and the sync list given with the lists.)
                crate::drvcall::count(
                    crate::drvcall::K::ExecuteSaved,
                    ecl::saved(parts.iter().filter(|&&n| firsts.get(n).is_some()).count(), sync_as.is_some()),
                );
                Vec::new()
            } else {
                crate::drvcall::count(crate::drvcall::K::ExecuteSaved, ecl::saved(0, sync_as.is_some()));
                parts.iter().filter_map(|&n| firsts.get(n).copied()).collect()
            };
            // (`VICTORY_CARD_GAPS=1`: when the CPU was in the calls that gave the card this work.)
            #[cfg(feature = "diagnostics")]
            let entered = if stamped && spans::gaps_on() { crate::timeline::ticks() } else { 0 };
            // The calls that give the card this submission (the lists in parts, the signal of its number, the card's clock, the
            // note that the card is kept awake) are made by the ordered thread of `sendq` when it is on, and the lane goes on
            // to register the flight with the number it took; a submission over lanes keeps its route and is made here.
            if route.is_none() && sendq::on() {
                let queue = self.queue.clone();
                let fence = self.fence.clone();
                let value = *submitted;
                let clock = !on_compute;
                #[cfg(feature = "diagnostics")]
                let sync = if entered != 0 {
                    card.as_ref().and_then(|c| c.stamps.map(|slot| (c.sync_call.0, c.sync_call.1, slot, c.sync_call.2)))
                } else {
                    None
                };
                sendq::send(Box::new(move || {
                    // SAFETY: closed lists; the fence is ours. (sendq: the sender's own calls, in the order given)
                    let signalled = unsafe {
                        // (`VICTORY_HEAP_FENCE`: the queue waits for the round of the heaps' records, in the order of the sends.)
                        if let Some((fence, value)) = &heaps_gate
                            && let Err(e) = queue.Wait(fence, *value)
                        {
                            fail(format_args!("a queue could not be told to wait for the heaps' records ({e})"));
                        }
                        for (at, call) in ecl::calls(&cuts, lists.len()).into_iter().enumerate() {
                            crate::drvcall::count(crate::drvcall::K::ExecuteLists, call.len() as u64);
                            let _called = crate::drvcall::time(crate::drvcall::K::Execute);
                            match sync_as.filter(|_| at == 0) {
                                Some(number) => super::landing::with_send(&ON_QUEUE, number, || queue.ExecuteCommandLists(&lists[call])),
                                None => queue.ExecuteCommandLists(&lists[call]),
                            }
                        }
                        let _called = crate::drvcall::time(crate::drvcall::K::Signal);
                        queue.Signal(&fence, value)
                    };
                    let Some(host) = host() else {
                        fail(format_args!("the host went away with a submission to send"));
                    };
                    #[cfg(feature = "diagnostics")]
                    if entered != 0 {
                        host.span_called(entered, crate::timeline::ticks(), sync);
                    }
                    awake::sent(&host.device);
                    #[cfg(feature = "diagnostics")]
                    crate::timeline::sent(sending, value, stamp);
                    if clock {
                        host.card_sent();
                    }
                    if let Err(e) = signalled {
                        fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                    }
                }));
                stage.next("submit: noting what is in the air");
                phase.next(crate::crit::p::NOTE);
            } else {
                // Behind every send given to the thread before (a flip of the switch, or a submission over lanes).
                sendq::barrier();
                // SAFETY: closed lists; the fence is ours.
                let signalled = unsafe {
                    if let Some(route) = route.as_mut() {
                        route.waits(self);
                    }
                    let queue = route.as_ref().map_or(&self.queue, |r| r.queue(self));
                    if let Some((fence, value)) = &heaps_gate
                        && let Err(e) = queue.Wait(fence, *value)
                    {
                        fail(format_args!("a queue could not be told to wait for the heaps' records ({e})"));
                    }
                    for (at, call) in ecl::calls(&cuts, lists.len()).into_iter().enumerate() {
                        crate::drvcall::count(crate::drvcall::K::ExecuteLists, call.len() as u64);
                        let _called = crate::drvcall::time(crate::drvcall::K::Execute);
                        match sync_as.filter(|_| at == 0) {
                            Some(number) => super::landing::with_send(&ON_QUEUE, number, || queue.ExecuteCommandLists(&lists[call])),
                            None => queue.ExecuteCommandLists(&lists[call]),
                        }
                    }
                    let _called = crate::drvcall::time(crate::drvcall::K::Signal);
                    match route.as_mut() {
                        Some(route) => route.signal(self, *submitted),
                        None => self.queue.Signal(&self.fence, *submitted),
                    }
                };
                #[cfg(feature = "diagnostics")]
                if entered != 0 {
                    let sync = card.as_ref().and_then(|c| c.stamps.map(|slot| (c.sync_call.0, c.sync_call.1, slot, c.sync_call.2)));
                    self.span_called(entered, crate::timeline::ticks(), sync);
                }
                awake::sent(&self.device);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                if !on_compute {
                    self.card_sent();
                }
                stage.next("submit: noting what is in the air");
                phase.next(crate::crit::p::NOTE);
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                }
            }
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
                pending,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        // (A submission that is waited for: behind the sends the ordered thread has been given.)
        sendq::barrier();
        let mut ecl_us = 0u64;
        let mut all_waited = true;
        // `VICTORY_BAKE_NOWAIT`: sent and signalled, not waited for here ([`no_wait_ok`]).
        let unwaited = no_wait_ok(runs, route.is_some(), declared.is_empty(), card.is_none());
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                if let Some(route) = route.as_mut() {
                    route.waits(self);
                }
                let queue = route.as_ref().map_or(&self.queue, |r| r.queue(self));
                let calling = std::time::Instant::now();
                queue.ExecuteCommandLists(group);
                ecl_us += calling.elapsed().as_micros() as u64;
                if !on_compute {
                    self.card_sent();
                }
                let signalled = match route.as_mut() {
                    Some(route) => route.signal(self, *submitted),
                    None => self.queue.Signal(&self.fence, *submitted),
                };
                if unwaited && signalled.is_ok() {
                    // The card runs it behind everything sent before and before anything sent after: the caller waits for
                    // the number when it needs the lists back.
                    all_waited = false;
                    SYNC_ORDERED.set(*submitted);
                    #[cfg(feature = "diagnostics")]
                    crate::timeline::sent(sending, *submitted, stamp);
                    let _ = (i, started);
                    continue;
                }
                let waited = signalled.and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        waits::note(waits::Wait::CardFence, started.elapsed().as_nanos() as u64);
                        working(true);
                        // The fence's number, not only the wait's return, says the card is done.
                        all_waited &= self.fence.GetCompletedValue() >= *submitted;
                    }
                    Err(e) => {
                        all_waited = false;
                        tracing::warn!(error = %e, "host submission not waited for");
                    }
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                if super::cmdtrace::on() {
                    super::cmdtrace::list(crate::queue::presented(), this_submission, i, runs[i].queue_kind(), &runs[i].ordered(frequency));
                }
                let slow = runs[i].slowest(frequency, usize::MAX);
                // (The list's commands added up, by the pipelines it binds: to put beside the laps of an untimed run.)
                spans::timed_list(runs[i].with_pipeline_names(spans::label_of), slow.iter().map(|(ms, _)| *ms).sum());
                for (ms, op) in slow {
                    crate::copystat::command_took(&op, ms, runs[i].queue_kind());
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        if SYNC_ORDERED.get() == 0 {
            FINISHED.store(this_submission, Ordering::Release);
            bury(this_submission);
        }
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        SYNC_WAITED.set(all_waited);
        SYNC_SPLIT.set([
            before_us,
            (prepared - started).saturating_sub(settled).as_micros() as u64,
            ecl_us,
            gpu.as_micros() as u64,
            entry.elapsed().as_micros() as u64,
        ]);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*ON_QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    pub(super) fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }
}

#[cfg(test)]
mod sweep_tests {
    #[test]
    fn the_forced_sweep_waits_1500_ms_unless_told_otherwise_and_never_less_than_100() {
        assert_eq!(super::force_of(None), 1500);
        assert_eq!(super::force_of(Some("6000")), 6000);
        assert_eq!(super::force_of(Some(" 250 ")), 250);
        assert_eq!(super::force_of(Some("5")), 100);
        assert_eq!(super::force_of(Some("soon")), 1500);
        assert_eq!(super::force_of(Some("")), 1500);
    }
}

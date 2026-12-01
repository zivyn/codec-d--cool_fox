//! `VICTORY_BAKE_CHUNK=<MB>` (off): the pass ahead of a decoration bake in chunks, submitted by a thread of its own.
//!
//! What it does today (`draw.rs` `State::early_textures`, bake1.md and present4.md): one pass over every slot due makes
//! the textures, their staging and the copies into ONE list (up to 2 GiB of staging alive at once), and only then the
//! list is closed, submitted and waited for, on the same thread, with the translators that record the title's lists
//! standing at `BAKE_UPLOAD` and the title's present behind them: pass 419-708 ms, then `submit_and_wait` 658-771 ms,
//! one after the other (present4 section 2).
//!
//! With the switch the pass fills a list until it holds a chunk of bytes (192 MB, or the number of megabytes the
//! variable says), closes it and hands it to a thread of ours that submits it the way a bake always was
//! (`Host::execute_sync_internal`: the flights settled, the preparation, `ExecuteCommandLists`, a wait for the fence,
//! so every guarantee of that path stays), and goes on with the next chunk in another list of a ring of
//! [`RING`] lists while the thread prepares and runs the first. A list comes back to the ring when its submission has
//! been waited for and it is reset; when none is free the pass waits for one (the staging held is then at most
//! [`RING`] chunks, not 2 GiB, and the pieces of staging the reset lets go of are free at once, `pool::ripe_pieces`).
//! Chunks that queued while the thread was busy go in one submission, so the fixed cost of a submission is paid
//! once for them.
//!
//! **The rule BAKE1 stands on is kept**: a slot is published (its descriptor goes live) only after the fence of the
//! chunk that holds ITS copy has been waited for, by the pass's own thread, under `BAKE_UPLOAD`, never by the submitting
//! thread; the bake draw is recorded after the last chunk has landed. `BAKE_UPLOAD` is NOT released between chunks:
//! the next translator that records a bake draw would find slots that were taken from the queue (`texture_slot_done`)
//! but are not published yet, and bake from their stand-ins (the n01 specks, grey patches).
//!
//! Not done, said so the next reader does not look for it: the submission lock is held by the submitting thread from
//! the preparation to the end of the card's copy (a submission that is waited for), so the preparation of chunk k+1
//! does not overlap the card's copy of chunk k, only the pass does. A submission sent ahead like the title's lists
//! (`execute_own`, a flight) would overlap those too, but it joins stage A's thread (`front::join`), which can be
//! waiting for the very translator that sends it. The line of the first bake says how much of `submit_and_wait` is
//! the card's (`card_ms`) and how much the CPU's (`prepare_ms`, `before_ms`).

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::host::HostList;
use crate::resource::HostTexture;

/// The size of a chunk when the variable only says "on" (`=1`).
pub(crate) const DEFAULT_MB: u64 = 192;
const MIN_MB: u64 = 16;
const MAX_MB: u64 = 1024;

/// Lists of the ring: the one the pass records into, and three with the submitting thread (one in its submission, two
/// queued behind it, which go in one call when it comes back: the fixed cost of a submission is paid once for them).
pub(crate) const RING: usize = 4;

/// The chunk size in bytes that the text of `VICTORY_BAKE_CHUNK` asks for: none for no text, `0` and a text that is not
/// a number; [`DEFAULT_MB`] for `1` and `on`; else the megabytes, from 16 to 1,024.
pub(crate) fn chunk_of(text: Option<&str>) -> Option<u64> {
    let text = text?.trim();
    if text.eq_ignore_ascii_case("on") {
        return Some(DEFAULT_MB << 20);
    }
    match text.parse::<u64>().ok()? {
        0 => None,
        1 => Some(DEFAULT_MB << 20),
        n => Some(n.clamp(MIN_MB, MAX_MB) << 20),
    }
}

/// [`chunk_of`] of the variable, read once. `None`: the bake's pass is one list, as before.
pub(crate) fn chunk_bytes() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| chunk_of(std::env::var("VICTORY_BAKE_CHUNK").ok().as_deref()))
}

/// Whether `VICTORY_BAKE_NOWAIT` is on: a chunk's submission is not waited for by the submission itself when that is
/// safe (`Host::allow_no_wait`: the lists only copy into textures, one queue); the chunk thread answers the pass as soon
/// as the lists are on the queue, so the slots are published then, and waits for the card by itself before it resets the
/// lists. Only has an effect with `VICTORY_BAKE_CHUNK`. Read once.
pub(crate) fn no_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| no_wait_of(std::env::var("VICTORY_BAKE_NOWAIT").ok().as_deref()))
}

/// [`no_wait`] by the text of the variable: `1` or `on`.
pub(crate) fn no_wait_of(text: Option<&str>) -> bool {
    text.is_some_and(|t| {
        let t = t.trim();
        t == "1" || t.eq_ignore_ascii_case("on")
    })
}

/// A slot whose upload is in a chunk: its index, the handle it had and the key of its view (`publish_uploaded_slot`).
pub(crate) type Slot = (u32, u64, u64);

/// What decides, with no list and no thread: which bytes are in which chunk, which chunks are with the card, and which
/// slots may be published. A slot comes out of [`Tracker::publishable`] once, and only after [`Tracker::done`] of the chunk
/// it was sealed in.
pub(crate) struct Tracker<P> {
    chunk: u64,
    ring: usize,
    open: u64,
    sealed: VecDeque<Sealed<P>>,
    next: u64,
    held: u64,
    peak: u64,
}

struct Sealed<P> {
    seq: u64,
    bytes: u64,
    done: bool,
    slots: Vec<P>,
}

impl<P> Tracker<P> {
    pub(crate) fn new(chunk: u64, ring: usize) -> Self {
        Tracker {
            chunk,
            ring,
            open: 0,
            sealed: VecDeque::new(),
            next: 0,
            held: 0,
            peak: 0,
        }
    }

    /// `bytes` of staging were recorded into the open chunk.
    pub(crate) fn add_bytes(&mut self, bytes: u64) {
        self.open += bytes;
        self.held += bytes;
        self.peak = self.peak.max(self.held);
    }

    /// The open chunk holds a chunk's bytes (a texture that crosses the line stays in it: a chunk is the bytes asked
    /// for and at most one texture more).
    pub(crate) fn full(&self) -> bool {
        self.open >= self.chunk
    }

    pub(crate) fn open_bytes(&self) -> u64 {
        self.open
    }

    /// Chunks sealed whose submission has not been waited for.
    pub(crate) fn in_flight(&self) -> usize {
        self.sealed.iter().filter(|s| !s.done).count()
    }

    /// Whether the next chunk has no list: the ring's other lists (the one the pass records into is one) are all sealed
    /// ones in flight.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn must_wait(&self) -> bool {
        self.in_flight() + 1 >= self.ring
    }

    /// The open chunk is closed with the `slots` it holds the copies of; its number. Nothing of it is published until
    /// [`Tracker::done`].
    pub(crate) fn seal(&mut self, slots: Vec<P>) -> u64 {
        let seq = self.next;
        self.next += 1;
        self.sealed.push_back(Sealed {
            seq,
            bytes: std::mem::take(&mut self.open),
            done: false,
            slots,
        });
        seq
    }

    /// The open chunk recorded nothing that goes to the card: its bytes are not held.
    pub(crate) fn drop_open(&mut self) {
        self.held = self.held.saturating_sub(std::mem::take(&mut self.open));
    }

    /// The submission of chunk `seq` was waited for.
    pub(crate) fn done(&mut self, seq: u64) {
        if let Some(s) = self.sealed.iter_mut().find(|s| s.seq == seq && !s.done) {
            s.done = true;
            self.held = self.held.saturating_sub(s.bytes);
        }
    }

    /// The slots of chunks that are done and were not handed out yet, by chunk, in the order the chunks were sealed.
    pub(crate) fn publishable(&mut self) -> Vec<(u64, Vec<P>)> {
        let mut out = Vec::new();
        let mut rest = VecDeque::new();
        for s in self.sealed.drain(..) {
            if s.done {
                out.push((s.seq, s.slots));
            } else {
                rest.push_back(s);
            }
        }
        self.sealed = rest;
        out
    }

    /// Chunks sealed and not handed out.
    pub(crate) fn outstanding(&self) -> usize {
        self.sealed.len()
    }

    /// The most bytes held at once (open chunk and chunks not done).
    pub(crate) fn peak(&self) -> u64 {
        self.peak
    }
}

/// The lists of the ring: made as needed up to a capacity, given back when their chunk has landed.
pub(crate) struct Ring<L> {
    free: Vec<L>,
    made: usize,
    cap: usize,
}

impl<L> Ring<L> {
    pub(crate) fn new(free: Vec<L>, cap: usize) -> Self {
        let made = free.len();
        Ring { free, made, cap }
    }

    /// A list for the next chunk: a free one, else a new one while there are fewer than the capacity; `None`: all are with
    /// the submitting thread, wait for one.
    pub(crate) fn take(&mut self, make: impl FnOnce() -> Option<L>) -> Option<L> {
        if let Some(list) = self.free.pop() {
            return Some(list);
        }
        if self.made < self.cap {
            let list = make()?;
            self.made += 1;
            return Some(list);
        }
        None
    }

    pub(crate) fn give(&mut self, list: L) {
        self.free.push(list);
    }

    pub(crate) fn made(&self) -> usize {
        self.made
    }
}

/// What the chunks need of the host: the real one has lists and a card, the tests' has none of them.
pub(crate) trait Driver<L>: Send + Sync + 'static {
    /// A new list, open for recording.
    fn make(&self) -> Option<L>;
    /// Whether the list recorded anything that goes to the card.
    fn has_work(&self, list: &L) -> bool;
    fn close(&self, list: &L);
    /// Submits the closed lists in one submission and returns when the card has run them (and whatever such a
    /// submission does after its wait). `waited` says the fence was waited for and has reached the submission's number:
    /// a submission that was not (the host warns "not waited for") leaves the card reading the lists' staging.
    fn submit(&self, lists: &[&L]) -> Option<Submitted>;
    /// What a bake does when it recorded no upload but has slots that need the flights settled.
    fn settle(&self);
    /// Empty the list for the next chunk. With `waited` (the fence of its submission has been reached) the staging it
    /// held is free at once; without, it rests as it always did.
    fn reset(&self, list: &L, waited: bool);
    /// Staging alive, in MiB: the textures' staging objects, and the pool's blocks.
    fn staging_mb(&self) -> [u64; 2] {
        [0, 0]
    }
    /// Waits for the card to reach the submission `number` that [`Submitted::ordered`] named; false if that cannot be
    /// known (the list is then never reset).
    fn wait(&self, _number: u64) -> bool {
        true
    }
    /// A list that came back after its bake was over (the pass is gone): keeps it for the next bake, or drops it.
    fn stash(&self, _list: L) {}
}

/// What a submission says of itself.
#[derive(Clone, Copy)]
pub(crate) struct Submitted {
    /// Where it spent its time (`Host::last_sync_split`).
    pub(crate) split: [u64; 5],
    /// The wait for its fence ran and the fence reached its number.
    pub(crate) waited: bool,
    /// `VICTORY_BAKE_NOWAIT`: not 0 = the submission was sent and signalled with this number and NOT waited for; the
    /// card runs it behind everything sent before it and before everything sent after it, and the lists must not be
    /// reset before [`Driver::wait`] of the number.
    pub(crate) ordered: u64,
}

struct Job<L> {
    list: Option<L>,
    seq: u64,
    sent: Instant,
    reply: Sender<Done<L>>,
    /// The textures that must live until the card has run the list: the thread lets them go after its reset.
    keep: Vec<Arc<HostTexture>>,
}

struct Done<L> {
    list: Option<L>,
    seq: u64,
    queued_us: u64,
    submit_us: u64,
    /// Where the submission spent its time (`Host::last_sync_split`), on the first chunk of a submission only.
    split: Option<[u64; 5]>,
    /// How many chunks the submission held.
    batch: usize,
    /// The submission panicked on the thread (the list is not given back: its state is not known).
    failed: bool,
    /// `VICTORY_BAKE_NOWAIT`: the submission is on the queue and not waited for. The slots of this chunk may be
    /// published (the copies run before anything that is sent after them); its list is NOT in this answer: it comes in
    /// another, `returned`, when the thread has waited for the card and reset it.
    ordered: bool,
    /// The second answer of an `ordered` chunk: its list, reset after the card was waited for.
    returned: bool,
}

/// What one submission of a batch came to.
struct Outcome {
    split: Option<[u64; 5]>,
    /// Not 0: sent and not waited for ([`Submitted::ordered`]); the lists are not reset.
    ordered: u64,
}

/// The thread that submits: takes what is waiting, submits it in one call, resets the lists, answers each job. A panic
/// in the driver is caught and answered as a failure (the pass that waits for it fails with a message, and the thread
/// goes on for the next bake); an answer nobody waits for any more is dropped.
///
/// With a submission that was sent and not waited for (`VICTORY_BAKE_NOWAIT`) each job is answered at once as `ordered`
/// (its slots may be published: the copies are on the queue ahead of anything sent later), and then the thread waits
/// for the card on the reaper's thread, resets the lists and gives each back in a second answer (`returned`); a pass that is over by then
/// leaves the list to [`Driver::stash`].
fn serve<L: Send + 'static>(rx: Receiver<Job<L>>, driver: Arc<dyn Driver<L>>, reaper: Sender<Reap<L>>) {
    while let Ok(first) = rx.recv() {
        let mut batch = vec![first];
        while let Ok(more) = rx.try_recv() {
            batch.push(more);
        }
        let picked = Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let runs: Vec<&L> = batch.iter().filter_map(|j| j.list.as_ref()).collect();
            if runs.is_empty() {
                driver.settle();
                return None;
            }
            let submitted = driver.submit(&runs);
            let ordered = submitted.map_or(0, |s| s.ordered);
            if ordered == 0 {
                let waited = submitted.is_some_and(|s| s.waited);
                for list in &runs {
                    driver.reset(list, waited);
                }
            }
            Some(Outcome { split: submitted.map(|s| s.split), ordered })
        }));
        let (split, ordered, failed) = match result {
            Ok(outcome) => (outcome.as_ref().and_then(|o| o.split), outcome.map_or(0, |o| o.ordered), false),
            Err(_) => {
                tracing::error!("a submission of a decoration bake's chunks panicked (VICTORY_BAKE_CHUNK)");
                (None, 0, true)
            }
        };
        let submit_us = picked.elapsed().as_micros() as u64;
        let n = batch.len();
        // What the thread still holds for the card (ordered): where to answer, the chunk, its list, its textures.
        let mut held: Vec<(Sender<Done<L>>, u64, L, Vec<Arc<HostTexture>>)> = Vec::new();
        for (i, job) in batch.into_iter().enumerate() {
            let hold = ordered != 0 && !failed && job.list.is_some();
            let done = Done {
                list: None,
                seq: job.seq,
                queued_us: picked.saturating_duration_since(job.sent).as_micros() as u64,
                submit_us,
                split: if i == 0 { split } else { None },
                batch: n,
                failed,
                ordered: hold,
                returned: false,
            };
            if hold {
                let _ = job.reply.send(done);
                if let Some(list) = job.list {
                    held.push((job.reply, job.seq, list, job.keep));
                }
            } else {
                let list = if failed { None } else { job.list };
                let _ = job.reply.send(Done { list, ..done });
            }
        }
        if held.is_empty() {
            continue;
        }
        // The card is waited for and the lists reset on the reaper's thread, so this one goes on to the next batch
        // while the card runs this one (the preparation of chunk k+1 overlaps the card's copy of k).
        let handed = Reap { ordered, submit_us, held };
        if let Err(gone) = reaper.send(handed) {
            reap_one(&*driver, gone.0);
        }
    }
}

/// What the thread that submits hands to the one that waits for the card: the number to wait for and the chunks (where to
/// answer, the chunk, its list, its textures).
struct Reap<L> {
    ordered: u64,
    submit_us: u64,
    held: Vec<(Sender<Done<L>>, u64, L, Vec<Arc<HostTexture>>)>,
}

/// The thread that waits for the card after a submission that was sent and not waited for, resets the lists and gives each
/// back in a second answer, in the order the chunks were sent.
fn reap<L: Send + 'static>(rx: Receiver<Reap<L>>, driver: Arc<dyn Driver<L>>) {
    while let Ok(one) = rx.recv() {
        reap_one(&*driver, one);
    }
}

fn reap_one<L: Send + 'static>(driver: &dyn Driver<L>, one: Reap<L>) {
    let Reap { ordered, submit_us, held } = one;
    // The card must have run the lists before they are reset: the staging they hold is free only then.
    let reached = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| driver.wait(ordered))).unwrap_or(false);
    for (reply, seq, list, keep) in held {
        let answer = |list: Option<L>, failed: bool| Done {
            list,
            seq,
            queued_us: 0,
            submit_us,
            split: None,
            batch: 1,
            failed,
            ordered: false,
            returned: true,
        };
        if !reached {
            // The card's progress is not known (the device is gone): the list is left as it is, not reset and not
            // given back, so nothing the card may still read is freed.
            tracing::error!("the card could not be waited for after a decoration bake's chunk (VICTORY_BAKE_NOWAIT)");
            std::mem::forget(list);
            std::mem::forget(keep);
            let _ = reply.send(answer(None, true));
            continue;
        }
        let reset = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| driver.reset(&list, true)));
        drop(keep);
        let back = if reset.is_ok() { answer(Some(list), false) } else { answer(None, true) };
        if let Err(gone) = reply.send(back)
            && let Some(list) = gone.0.list
        {
            driver.stash(list);
        }
    }
}

/// A thread that serves `driver`, and the way to send it jobs.
fn spawn<L: Send + 'static>(driver: Arc<dyn Driver<L>>, name: &str) -> Sender<Job<L>> {
    let (tx, rx) = channel();
    let (reaper, reaps) = channel();
    let waiting = driver.clone();
    std::thread::Builder::new()
        .name(format!("{name}-reap"))
        .spawn(move || reap(reaps, waiting))
        .expect("a thread that waits for the bake's chunks");
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || serve(rx, driver, reaper))
        .expect("a thread for the bake's chunks");
    tx
}

/// What one chunk did, for the bake's line.
#[derive(Default, Clone, Copy)]
struct ChunkStat {
    bytes: u64,
    /// The pass thread: from the chunk's first slot to its seal.
    pass_us: u64,
    /// From the seal to the submitting thread taking it up.
    queued_us: u64,
    /// The submitting thread: its submission (with the chunks it shared it with) and the reset.
    submit_us: u64,
}

/// The totals of one bake in chunks, for `Parts::report`.
#[derive(Default)]
pub(crate) struct Summary {
    pub(crate) chunks: usize,
    pub(crate) mb: String,
    pub(crate) pass_ms: String,
    pub(crate) queued_ms: String,
    pub(crate) submit_ms: String,
    pub(crate) ring_wait_ms: f64,
    pub(crate) final_wait_ms: f64,
    pub(crate) peak_held_mb: u64,
    pub(crate) peak_staging_live_mb: u64,
    pub(crate) peak_staging_blocks_mb: u64,
    pub(crate) published_early: u64,
    pub(crate) published_late: u64,
    pub(crate) submissions: u64,
    /// Summed over the submissions: before, prepare, the call, the card (the call in it), the whole call, in ms.
    pub(crate) split_ms: [f64; 5],
    pub(crate) lists_made: usize,
    /// Chunks answered `ordered` (`VICTORY_BAKE_NOWAIT`): published without the pass having waited for the card.
    pub(crate) unwaited: u64,
}

fn list_of(values: impl Iterator<Item = f64>) -> String {
    let all: Vec<String> = values.take(24).map(|v| format!("{v:.0}")).collect();
    all.join("/")
}

/// The pass's chunks of one bake: records into the list in hand, seals it when it holds a chunk, and gives back the
/// slots whose chunk has landed.
pub(crate) struct Chunker<L: Send + 'static> {
    driver: Arc<dyn Driver<L>>,
    to_thread: Sender<Job<L>>,
    reply: Sender<Done<L>>,
    back: Receiver<Done<L>>,
    tracker: Tracker<Slot>,
    ring: Ring<L>,
    cur: Option<L>,
    /// Lists with the submitting thread (sent, not given back yet): with `VICTORY_BAKE_NOWAIT` a chunk can be done
    /// (its slots published) while its list is not back.
    with_thread: usize,
    stats: Vec<ChunkStat>,
    opened: Instant,
    summary: Summary,
    /// No list could be made for the next chunk: the pass goes on in the one it has (a bigger chunk), as a bake whose
    /// first list could not be made goes on in one list as before.
    nolist: bool,
    /// How often a wait for a chunk says it is long, and how long it may be before the pass gives up.
    poll: Duration,
    limit: Duration,
}

impl<L: Send + 'static> Chunker<L> {
    /// A chunker for a bake: `free` are the lists kept from the last one.
    pub(crate) fn new(
        chunk: u64,
        free: Vec<L>,
        driver: Arc<dyn Driver<L>>,
        to_thread: Sender<Job<L>>,
    ) -> Option<Self> {
        let (reply, back) = channel();
        let mut ring = Ring::new(free, RING);
        let cur = ring.take(|| driver.make())?;
        Some(Chunker {
            driver,
            to_thread,
            reply,
            back,
            tracker: Tracker::new(chunk, RING),
            ring,
            cur: Some(cur),
            with_thread: 0,
            stats: Vec::new(),
            opened: Instant::now(),
            summary: Summary::default(),
            nolist: false,
            poll: Duration::from_secs(5),
            limit: Duration::from_secs(60),
        })
    }

    /// The list the pass records into now. (There always is one while the pass runs: `rotate` has the next before it
    /// seals this one, and only `finish` leaves none.)
    pub(crate) fn current(&self) -> &L {
        self.cur.as_ref().expect("a chunk's list")
    }

    /// `bytes` of staging were recorded into the current list.
    pub(crate) fn note(&mut self, bytes: u64) {
        if self.tracker.open_bytes() == 0 {
            self.opened = Instant::now();
        }
        self.tracker.add_bytes(bytes);
    }

    pub(crate) fn full(&self) -> bool {
        !self.nolist && self.tracker.full()
    }

    /// No list could be made for the next chunk ([`Chunker::rotate`]): the open list stays open.
    pub(crate) fn no_list(&self) -> bool {
        self.nolist
    }

    fn sample(&mut self) {
        let [live, blocks] = self.driver.staging_mb();
        self.summary.peak_staging_live_mb = self.summary.peak_staging_live_mb.max(live);
        self.summary.peak_staging_blocks_mb = self.summary.peak_staging_blocks_mb.max(blocks);
    }

    /// Closes the current list into the line of the submitting thread, with the slots (`publish`) whose uploads are in it
    /// and the textures that must live until it has run (`keep`); the pass goes on in `next`, if there is one.
    fn seal(&mut self, publish: Vec<Slot>, keep: Vec<Arc<HostTexture>>, next: Option<L>) {
        let Some(list) = self.cur.take() else {
            return;
        };
        let pass_us = self.opened.elapsed().as_micros() as u64;
        if self.driver.has_work(&list) {
            self.driver.close(&list);
            let bytes = self.tracker.open_bytes();
            let seq = self.tracker.seal(publish);
            self.stats.push(ChunkStat {
                bytes,
                pass_us,
                ..ChunkStat::default()
            });
            self.with_thread += 1;
            self.send(Job {
                list: Some(list),
                seq,
                sent: Instant::now(),
                reply: self.reply.clone(),
                keep,
            });
            self.cur = next;
        } else {
            // Nothing for the card in it: the list stays open for the next chunk (the one made for it goes back to the
            // ring). Slots that need no upload still need the flights settled before they show.
            self.cur = Some(list);
            if let Some(next) = next {
                self.ring.give(next);
            }
            self.tracker.drop_open();
            if !publish.is_empty() {
                let seq = self.tracker.seal(publish);
                self.stats.push(ChunkStat {
                    pass_us,
                    ..ChunkStat::default()
                });
                self.send(Job {
                    list: None,
                    seq,
                    sent: Instant::now(),
                    reply: self.reply.clone(),
                    keep,
                });
            }
        }
    }

    /// Gives the thread a job. A thread that is gone (the channel is closed) is a failure the pass says at once, not a
    /// wait that never ends.
    fn send(&self, job: Job<L>) {
        if self.to_thread.send(job).is_err() {
            panic!(
                "the thread that submits the chunks of a decoration bake is gone (VICTORY_BAKE_CHUNK)"
            );
        }
    }

    fn land(&mut self, done: Done<L>) {
        if done.failed {
            panic!(
                "a submission of a decoration bake's chunk {} failed on the thread that submits them (VICTORY_BAKE_CHUNK; see the log)",
                done.seq
            );
        }
        if done.returned {
            // The second answer of a chunk that was published at its first: its list, reset after the card was waited for.
            self.with_thread = self.with_thread.saturating_sub(1);
            if let Some(list) = done.list {
                self.ring.give(list);
            }
            return;
        }
        if done.ordered {
            self.summary.unwaited += 1;
        }
        self.tracker.done(done.seq);
        if let Some(stat) = self.stats.get_mut(done.seq as usize) {
            stat.queued_us = done.queued_us;
            stat.submit_us = done.submit_us;
        }
        if let Some(split) = done.split {
            self.summary.submissions += 1;
            for (sum, us) in self.summary.split_ms.iter_mut().zip(split) {
                *sum += us as f64 / 1e3;
            }
        } else if done.list.is_none() && done.batch == 1 {
            // (A settle for slots that needed no copy.)
            self.summary.submissions += 1;
        }
        if let Some(list) = done.list {
            self.with_thread = self.with_thread.saturating_sub(1);
            self.ring.give(list);
        }
    }

    /// Waits for one chunk to land (the thread answers in order): says so every `poll`, and gives up after `limit` (the
    /// host itself resets a submission that runs for about 2 s).
    fn wait_one(&mut self) {
        let began = Instant::now();
        loop {
            match self.back.recv_timeout(self.poll) {
                Ok(done) => return self.land(done),
                Err(RecvTimeoutError::Timeout) => {
                    tracing::warn!(
                        waited_s = began.elapsed().as_secs(),
                        in_flight = self.tracker.in_flight(),
                        "a decoration bake's chunk has not come back from the submitting thread (VICTORY_BAKE_CHUNK)"
                    );
                    if began.elapsed() >= self.limit {
                        panic!(
                            "a decoration bake's chunk did not come back from the submitting thread in {} s (VICTORY_BAKE_CHUNK)",
                            began.elapsed().as_secs()
                        );
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("the thread that submits the chunks of a decoration bake went away")
                }
            }
        }
    }

    fn drain(&mut self) {
        while let Ok(done) = self.back.try_recv() {
            self.land(done);
        }
    }

    /// The slots of chunks that have landed, each once; the textures kept for them are let go.
    fn ready(&mut self) -> Vec<Slot> {
        let mut out = Vec::new();
        for (seq, slots) in self.tracker.publishable() {
            out.extend(slots);
        }
        out
    }

    /// A list for the next chunk: a free one, a new one, or (waiting for the thread) one that comes back. `None`: none
    /// can be made and none is on its way.
    fn next_list(&mut self) -> Option<L> {
        loop {
            let driver = self.driver.clone();
            if let Some(list) = self.ring.take(|| driver.make()) {
                return Some(list);
            }
            // (A list can be with the thread after its chunk is done: `VICTORY_BAKE_NOWAIT`.)
            if self.with_thread == 0 {
                return None;
            }
            self.wait_one();
        }
    }

    /// The current chunk is full: gets a list for the next one first (waiting for the thread if all are with it), then
    /// seals this one and takes the slots of the chunks that have landed. Those may be published now: their copies have
    /// run. With no list to be had the pass goes on in this one (`publish` and `keep` stay where they are) and no more
    /// chunks are cut in this bake.
    pub(crate) fn rotate(
        &mut self,
        publish: &mut Vec<Slot>,
        keep: &mut Vec<Arc<HostTexture>>,
    ) -> Vec<Slot> {
        self.drain();
        let waiting = Instant::now();
        let next = self.next_list();
        self.summary.ring_wait_ms += waiting.elapsed().as_secs_f64() * 1e3;
        match next {
            Some(next) => {
                self.seal(std::mem::take(publish), std::mem::take(keep), Some(next));
                self.sample();
                self.opened = Instant::now();
            }
            None => {
                self.nolist = true;
                tracing::warn!(
                    "no host list for the next chunk of a decoration bake: the pass goes on in one (VICTORY_BAKE_CHUNK)"
                );
            }
        }
        self.drain();
        let ready = self.ready();
        self.summary.published_early += ready.len() as u64;
        ready
    }

    /// The pass is over: seals the last chunk, waits for every one, and gives back the slots that are left.
    pub(crate) fn finish(&mut self, publish: Vec<Slot>, keep: Vec<Arc<HostTexture>>) -> Vec<Slot> {
        let waiting = Instant::now();
        self.seal(publish, keep, None);
        self.sample();
        while self.tracker.in_flight() > 0 {
            self.wait_one();
        }
        self.drain();
        self.summary.final_wait_ms = waiting.elapsed().as_secs_f64() * 1e3;
        let ready = self.ready();
        debug_assert_eq!(self.tracker.outstanding(), 0);
        self.summary.published_late += ready.len() as u64;
        ready
    }

    /// Room in the ring for the rounds of a sharded pass (`VICTORY_BAKE_SHARDS`): a round has up to `n` lists in hand at
    /// once, and the thread may hold two rounds' worth behind it, so the ring is [`RING`] plus `2 * n` lists. The staging
    /// held is still bounded by the byte budget of a round, not by the lists.
    pub(crate) fn widen(&mut self, n: usize) {
        self.ring.cap = self.ring.cap.max(RING + 2 * n);
    }

    /// Up to `n` lists for the shards of a round, in the order they are to be sealed in. Waits for the thread when all the
    /// lists are with it; fewer than `n` (even none) when no more can be made and none is on its way.
    pub(crate) fn take_shard_lists(&mut self, n: usize) -> Vec<L> {
        self.drain();
        let waiting = Instant::now();
        let mut lists = Vec::with_capacity(n);
        while lists.len() < n {
            let Some(list) = self.next_list() else {
                break;
            };
            lists.push(list);
        }
        self.summary.ring_wait_ms += waiting.elapsed().as_secs_f64() * 1e3;
        lists
    }

    /// Seals the list one shard of a round recorded into (not the one in hand): `bytes` of staging, the thread time the
    /// shard took, the slots whose copies are in it and the textures that must live until it has run. Shards are sealed
    /// in shard order, so the submission order is the shard order whichever thread ran which shard. A list with nothing
    /// for the card goes back to the ring; its slots (those that need no copy) still wait for a settle, as in [`seal`].
    pub(crate) fn seal_shard(
        &mut self,
        list: L,
        bytes: u64,
        pass_us: u64,
        publish: Vec<Slot>,
        keep: Vec<Arc<HostTexture>>,
    ) {
        if self.driver.has_work(&list) {
            self.driver.close(&list);
            self.tracker.add_bytes(bytes);
            let seq = self.tracker.seal(publish);
            self.stats.push(ChunkStat {
                bytes,
                pass_us,
                ..ChunkStat::default()
            });
            self.with_thread += 1;
            self.send(Job {
                list: Some(list),
                seq,
                sent: Instant::now(),
                reply: self.reply.clone(),
                keep,
            });
        } else {
            self.ring.give(list);
            if !publish.is_empty() {
                let seq = self.tracker.seal(publish);
                self.stats.push(ChunkStat {
                    pass_us,
                    ..ChunkStat::default()
                });
                self.send(Job {
                    list: None,
                    seq,
                    sent: Instant::now(),
                    reply: self.reply.clone(),
                    keep,
                });
            }
        }
    }

    /// After a round was sealed: takes the slots of the chunks that have landed (each once; their copies have run).
    pub(crate) fn round_sealed(&mut self) -> Vec<Slot> {
        self.sample();
        self.opened = Instant::now();
        self.drain();
        let ready = self.ready();
        self.summary.published_early += ready.len() as u64;
        ready
    }

    /// The bake's totals, for its line.
    pub(crate) fn summary(&mut self) -> Summary {
        let mut s = std::mem::take(&mut self.summary);
        s.chunks = self.stats.len();
        s.mb = list_of(self.stats.iter().map(|c| (c.bytes >> 20) as f64));
        s.pass_ms = list_of(self.stats.iter().map(|c| c.pass_us as f64 / 1e3));
        s.queued_ms = list_of(self.stats.iter().map(|c| c.queued_us as f64 / 1e3));
        s.submit_ms = list_of(self.stats.iter().map(|c| c.submit_us as f64 / 1e3));
        s.peak_held_mb = self.tracker.peak() >> 20;
        s.lists_made = self.ring.made();
        s
    }

    /// The lists, to keep for the next bake (call after [`Chunker::finish`]).
    pub(crate) fn into_lists(mut self) -> Vec<L> {
        let mut lists: Vec<L> = std::mem::take(&mut self.ring.free);
        lists.extend(self.cur.take());
        lists
    }
}

/// The chunk lists of the real host: a list that is also `Send`, because the pass thread and the submitting thread
/// have it one after the other, never together.
pub(crate) struct ChunkList(pub(crate) HostList);
// SAFETY: a chunk's list is recorded into by the pass's thread, then handed whole to the submitting thread, which
// submits and resets it and hands it back; nobody else has a reference to it (`BAKE_UPLOAD` serializes the bakes).
unsafe impl Send for ChunkList {}

/// The real host's side.
struct Real;

impl Driver<Box<ChunkList>> for Real {
    fn make(&self) -> Option<Box<ChunkList>> {
        match crate::host::host()?.new_list() {
            Ok(list) => Some(Box::new(ChunkList(list))),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a chunk of a decoration bake");
                None
            }
        }
    }

    fn has_work(&self, list: &Box<ChunkList>) -> bool {
        list.0.has_recorded_work()
    }

    fn close(&self, list: &Box<ChunkList>) {
        list.0.close();
    }

    fn submit(&self, lists: &[&Box<ChunkList>]) -> Option<Submitted> {
        let gpu = crate::host::host()?;
        let runs: Vec<&HostList> = lists.iter().map(|l| &l.0).collect();
        // `VICTORY_BAKE_NOWAIT`: the submission may leave its wait out (`prepare::no_wait_ok` says when that is safe: if
        // it is not, it waits as always and `ordered` is 0).
        crate::host::Host::allow_no_wait(no_wait());
        gpu.execute_sync_internal_many(&runs);
        crate::host::Host::allow_no_wait(false);
        Some(Submitted {
            split: crate::host::Host::last_sync_split(),
            waited: crate::host::Host::last_sync_waited(),
            ordered: crate::host::Host::last_sync_ordered(),
        })
    }

    fn wait(&self, number: u64) -> bool {
        crate::host::host().is_some_and(|gpu| gpu.wait_number(number))
    }

    fn stash(&self, list: Box<ChunkList>) {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < RING {
            kept.push(list);
        }
    }

    fn settle(&self) {
        crate::host::settle_for_fence();
    }

    fn reset(&self, list: &Box<ChunkList>, waited: bool) {
        // The submission was waited for and its fence reached its number: the staging the list held is not read by the
        // card any more. Otherwise the pieces rest as they always did.
        let _ripe = waited.then(crate::pool::ripe_pieces);
        list.0.reset();
    }

    fn staging_mb(&self) -> [u64; 2] {
        [
            crate::texture::live_staging_bytes() >> 20,
            crate::pool::staging_bytes() >> 20,
        ]
    }
}

/// The lists kept from the last bake (at most [`RING`]).
static KEPT: Mutex<Vec<Box<ChunkList>>> = Mutex::new(Vec::new());

fn worker() -> Sender<Job<Box<ChunkList>>> {
    static TX: OnceLock<Sender<Job<Box<ChunkList>>>> = OnceLock::new();
    TX.get_or_init(|| spawn(Arc::new(Real), "victory-bake-chunks"))
        .clone()
}

/// The real chunker of a bake, with the lists the last one kept. `None`: no host.
pub(crate) fn begin(chunk: u64) -> Option<Chunker<Box<ChunkList>>> {
    crate::host::host()?;
    let free = std::mem::take(&mut *KEPT.lock().unwrap_or_else(|e| e.into_inner()));
    Chunker::new(chunk, free, Arc::new(Real), worker())
}

/// Keeps the lists of a bake that is over.
pub(crate) fn keep(lists: Vec<Box<ChunkList>>) {
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    // (Lists that came back late, after their bake, were stashed here by the thread: `VICTORY_BAKE_NOWAIT`.)
    kept.extend(lists);
    kept.truncate(RING);
}

impl Chunker<Box<ChunkList>> {
    /// The list the pass records into now, for the code that records into a `&HostList`. It is valid until the next
    /// [`Chunker::rotate`] or [`Chunker::finish`]; the box does not move while the chunker has it.
    pub(crate) fn current_list(&self) -> *const HostList {
        std::ptr::from_ref(&self.current().0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    const MB: u64 = 1 << 20;

    #[test]
    fn the_switch_reads_its_text() {
        assert_eq!(chunk_of(None), None);
        assert_eq!(chunk_of(Some("")), None);
        assert_eq!(chunk_of(Some("0")), None);
        assert_eq!(chunk_of(Some("abc")), None);
        assert_eq!(chunk_of(Some("1")), Some(192 * MB));
        assert_eq!(chunk_of(Some("on")), Some(192 * MB));
        assert_eq!(chunk_of(Some(" 256 ")), Some(256 * MB));
        assert_eq!(chunk_of(Some("2")), Some(16 * MB));
        assert_eq!(chunk_of(Some("99999")), Some(1024 * MB));
    }

    /// Where a pass cuts: the check is made before each texture, so a chunk is the bytes asked for and at most one
    /// texture more, and a texture bigger than the chunk is a chunk of its own.
    fn cuts(sizes: &[u64], chunk: u64) -> Vec<Vec<u64>> {
        let mut t: Tracker<u32> = Tracker::new(chunk, RING);
        let mut out: Vec<Vec<u64>> = vec![Vec::new()];
        for &size in sizes {
            if t.full() {
                t.seal(Vec::new());
                out.push(Vec::new());
            }
            t.add_bytes(size);
            out.last_mut().unwrap().push(size);
        }
        out
    }

    #[test]
    fn a_chunk_is_the_bytes_asked_for_and_at_most_one_texture_more() {
        let c = 192;
        // Below the line: one chunk. On the line: the next texture opens a new one.
        assert_eq!(cuts(&[100, 91], c), vec![vec![100, 91]]);
        assert_eq!(cuts(&[100, 92, 1], c), vec![vec![100, 92], vec![1]]);
        assert_eq!(cuts(&[100, 93, 1], c), vec![vec![100, 93], vec![1]]);
        // One over: the texture that crosses stays in its chunk.
        assert_eq!(cuts(&[191, 5, 5], c), vec![vec![191, 5], vec![5]]);
        // A texture bigger than a chunk is a chunk of its own.
        assert_eq!(cuts(&[500, 1, 1], c), vec![vec![500], vec![1, 1]]);
        assert_eq!(cuts(&[], c), vec![Vec::<u64>::new()]);
        // Nothing is lost or repeated.
        let sizes: Vec<u64> = (1..=40).map(|n| n * 7 % 61 + 1).collect();
        let flat: Vec<u64> = cuts(&sizes, 100).into_iter().flatten().collect();
        assert_eq!(flat, sizes);
    }

    #[test]
    fn a_slot_is_given_out_only_after_the_fence_of_its_chunk_and_once() {
        let mut t: Tracker<u32> = Tracker::new(10, 3);
        t.add_bytes(10);
        let a = t.seal(vec![1, 2]);
        t.add_bytes(10);
        let b = t.seal(vec![3]);
        // Nothing is done: nothing is given out.
        assert!(t.publishable().is_empty());
        // The second chunk's fence says nothing of the first's slots.
        t.done(b);
        assert_eq!(t.publishable(), vec![(b, vec![3])]);
        assert!(t.publishable().is_empty());
        t.add_bytes(10);
        let c = t.seal(vec![4]);
        t.done(a);
        t.done(c);
        // Both, in the order they were sealed, each once.
        assert_eq!(t.publishable(), vec![(a, vec![1, 2]), (c, vec![4])]);
        assert!(t.publishable().is_empty());
        // A fence that is told twice, or for a chunk that is not there, changes nothing.
        t.done(a);
        t.done(99);
        assert!(t.publishable().is_empty());
        assert_eq!(t.outstanding(), 0);
    }

    #[test]
    fn the_slots_of_the_open_chunk_are_never_given_out() {
        let mut t: Tracker<u32> = Tracker::new(10, 3);
        t.add_bytes(5);
        // Not sealed: there is nothing to be done and nothing to give.
        t.done(0);
        assert!(t.publishable().is_empty());
        assert_eq!(t.open_bytes(), 5);
        t.drop_open();
        assert_eq!(t.open_bytes(), 0);
    }

    #[test]
    fn the_ring_makes_lists_up_to_its_capacity_and_reuses_the_ones_given_back() {
        let mut made = 0;
        let mut ring: Ring<u32> = Ring::new(Vec::new(), RING);
        let mut lists = Vec::new();
        for _ in 0..RING {
            lists.push(
                ring.take(|| {
                    made += 1;
                    Some(made)
                })
                .unwrap(),
            );
        }
        assert_eq!(lists, (1..=RING as u32).collect::<Vec<_>>());
        // All are with the thread that submits: wait, and make none.
        assert_eq!(ring.take(|| panic!("a fourth list")), None);
        assert_eq!(ring.made(), RING);
        ring.give(2);
        assert_eq!(ring.take(|| panic!("a list was free")), Some(2));
        // Lists kept from the last bake count as made.
        let mut kept: Ring<u32> = Ring::new(vec![7, 8], RING);
        assert_eq!(kept.take(|| panic!("a list was free")), Some(8));
        assert_eq!(kept.take(|| panic!("a list was free")), Some(7));
        assert_eq!(kept.take(|| Some(9)), Some(9));
        assert_eq!(kept.take(|| Some(10)), Some(10));
        assert_eq!(kept.take(|| panic!("the ring is full")), None);
    }

    #[test]
    fn the_bytes_held_never_pass_the_ring() {
        // A pass that produces textures of 40 for chunks of 100, with the card taking the oldest chunk when asked.
        let mut t: Tracker<u32> = Tracker::new(100, RING);
        let mut flying = VecDeque::new();
        for _ in 0..200 {
            if t.full() {
                let seq = t.seal(Vec::new());
                flying.push_back(seq);
                while t.must_wait() {
                    t.done(flying.pop_front().unwrap());
                }
            }
            t.add_bytes(40);
        }
        // The open chunk (a chunk and one texture) and two sealed ones.
        assert!(t.peak() <= RING as u64 * (100 + 40), "peak {}", t.peak());
        assert!(t.peak() >= 100);
    }

    /// A host that has no card: a "list" is a number of bytes, a submission takes a little and records its order.
    struct Fake {
        submissions: Mutex<Vec<Vec<u32>>>,
        made: AtomicUsize,
        settled: AtomicUsize,
        /// The lists reset, and whether each reset was told its submission had been waited for.
        reset: Mutex<Vec<(u32, bool)>>,
        slow: AtomicBool,
        waited: AtomicBool,
        /// `make` fails once this many lists were made.
        make_until: AtomicUsize,
        /// The next submission panics.
        panic_next: AtomicBool,
        /// The number the submission says it was sent with and not waited for (0: it waited).
        ordered: AtomicU64,
        /// The numbers waited for, and the lists stashed after their bake.
        waits: Mutex<Vec<u64>>,
        stashed: Mutex<Vec<u32>>,
        /// How long `wait` takes, and how long a slow submission takes.
        wait_ms: AtomicU64,
        delay_ms: AtomicU64,
        /// The order of events: `s<lists>` submitted, `w` waited, `r<list>` reset.
        events: Mutex<Vec<String>>,
    }

    impl Driver<u32> for Fake {
        fn make(&self) -> Option<u32> {
            if self.made.load(Ordering::SeqCst) >= self.make_until.load(Ordering::SeqCst) {
                return None;
            }
            Some(self.made.fetch_add(1, Ordering::SeqCst) as u32)
        }
        fn has_work(&self, list: &u32) -> bool {
            *list != 99
        }
        fn close(&self, _: &u32) {}
        fn submit(&self, lists: &[&u32]) -> Option<Submitted> {
            if self.panic_next.swap(false, Ordering::SeqCst) {
                panic!("a submission that fails");
            }
            if self.slow.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(self.delay_ms.load(Ordering::SeqCst)));
            }
            self.submissions
                .lock()
                .unwrap()
                .push(lists.iter().map(|l| **l).collect());
            self.events.lock().unwrap().push(format!("s{}", lists.len()));
            Some(Submitted {
                split: [1, 2, 3, 4, 5],
                waited: self.waited.load(Ordering::SeqCst),
                ordered: self.ordered.load(Ordering::SeqCst),
            })
        }
        fn wait(&self, number: u64) -> bool {
            std::thread::sleep(Duration::from_millis(self.wait_ms.load(Ordering::SeqCst)));
            self.waits.lock().unwrap().push(number);
            self.events.lock().unwrap().push("w".into());
            true
        }
        fn stash(&self, list: u32) {
            self.stashed.lock().unwrap().push(list);
        }
        fn settle(&self) {
            self.settled.fetch_add(1, Ordering::SeqCst);
        }
        fn reset(&self, list: &u32, waited: bool) {
            self.reset.lock().unwrap().push((*list, waited));
            self.events.lock().unwrap().push(format!("r{list}"));
        }
    }

    fn fake(slow: bool) -> Arc<Fake> {
        Arc::new(Fake {
            submissions: Mutex::new(Vec::new()),
            made: AtomicUsize::new(0),
            settled: AtomicUsize::new(0),
            reset: Mutex::new(Vec::new()),
            slow: AtomicBool::new(slow),
            waited: AtomicBool::new(true),
            make_until: AtomicUsize::new(usize::MAX),
            panic_next: AtomicBool::new(false),
            ordered: AtomicU64::new(0),
            waits: Mutex::new(Vec::new()),
            stashed: Mutex::new(Vec::new()),
            wait_ms: AtomicU64::new(0),
            delay_ms: AtomicU64::new(20),
            events: Mutex::new(Vec::new()),
        })
    }

    /// A chunker of the fake host, with its own thread.
    fn chunker(host: &Arc<Fake>, chunk: u64) -> Chunker<u32> {
        let driver: Arc<dyn Driver<u32>> = host.clone();
        let tx = spawn(driver.clone(), "test-chunks");
        Chunker::new(chunk, Vec::new(), driver, tx).unwrap()
    }

    #[test]
    fn the_slots_of_a_pass_come_out_after_their_chunks_and_all_of_them_by_the_end() {
        let host = fake(true);
        let mut c = chunker(&host, 100);
        let mut want = Vec::new();
        let mut got = Vec::new();
        let mut publish: Vec<Slot> = Vec::new();
        for i in 0..60u32 {
            if c.full() {
                got.extend(c.rotate(&mut publish, &mut Vec::new()));
                // A chunk is 4 slots (4 x 30 bytes pass the 100): what has come out is of chunks the fake has submitted,
                // and (it records a submission before it answers) never of more.
                let submitted: usize = host.submissions.lock().unwrap().iter().map(Vec::len).sum();
                assert!(
                    got.len() <= 4 * submitted,
                    "{} slots out after {submitted} chunks submitted",
                    got.len()
                );
            }
            c.note(30);
            publish.push((i, 0, 0));
            want.push(i);
        }
        got.extend(c.finish(publish, Vec::new()));
        let mut order: Vec<u32> = got.iter().map(|s| s.0).collect();
        // Chunks land in the order they were sealed, so the slots come out in the order they were recorded.
        assert_eq!(order, want);
        order.sort_unstable();
        order.dedup();
        assert_eq!(order.len(), 60);
        let s = c.summary();
        assert!(s.chunks >= 10, "{} chunks", s.chunks);
        // RING lists in all, however many chunks: the ring is reused.
        assert_eq!(host.made.load(Ordering::SeqCst), RING);
        assert!(s.lists_made <= RING);
        // Every list that was submitted was reset after its submission, and told it had been waited for.
        let submitted: usize = host.submissions.lock().unwrap().iter().map(Vec::len).sum();
        assert_eq!(host.reset.lock().unwrap().len(), submitted);
        assert!(host.reset.lock().unwrap().iter().all(|(_, waited)| *waited));
        assert_eq!(submitted, s.chunks);
        assert!(
            s.published_early > 0,
            "the slots of the early chunks were published before the pass was over"
        );
        assert_eq!(s.published_early + s.published_late, 60);
        // Nothing was lost on the way back: every list is back for the next bake.
        assert_eq!(c.into_lists().len(), host.made.load(Ordering::SeqCst));
    }

    #[test]
    fn the_slots_of_the_last_chunk_wait_for_the_final_fence() {
        let host = fake(true);
        let mut c = chunker(&host, 1000);
        c.note(10);
        // Nothing is full: no rotation, so nothing may have been given out.
        assert!(!c.full());
        let out = c.finish(vec![(5, 1, 2), (6, 1, 2)], Vec::new());
        assert_eq!(out, vec![(5, 1, 2), (6, 1, 2)]);
        // The submission had run when they came out.
        assert_eq!(host.submissions.lock().unwrap().len(), 1);
        let s = c.summary();
        assert_eq!((s.published_early, s.published_late), (0, 2));
        assert!(
            s.final_wait_ms >= 15.0,
            "the wait for a 20 ms submission was {} ms",
            s.final_wait_ms
        );
        assert_eq!(s.split_ms, [0.001, 0.002, 0.003, 0.004, 0.005]);
    }

    #[test]
    fn a_chunk_with_nothing_for_the_card_leaves_its_list_open_and_slots_that_need_no_copy_wait_for_a_settle()
     {
        let host = fake(false);
        let mut c = chunker(&host, 100);
        // The fake says a list numbered 99 has no work: make the first list that.
        c.cur = Some(99);
        let out = c.finish(vec![(1, 0, 0)], Vec::new());
        assert_eq!(out, vec![(1, 0, 0)]);
        assert_eq!(host.settled.load(Ordering::SeqCst), 1);
        assert!(host.submissions.lock().unwrap().is_empty());
        // The list is still the pass's: it comes back to be kept.
        assert_eq!(c.into_lists(), vec![99]);
    }

    #[test]
    fn chunks_that_queue_behind_a_slow_submission_go_in_one_call() {
        let host = fake(true);
        let mut c = chunker(&host, 10);
        // Three chunks sealed at once while the thread is busy with the first.
        let mut out = Vec::new();
        for i in 0..3u32 {
            c.note(10);
            out.extend(c.rotate(&mut vec![(i, 0, 0)], &mut Vec::new()));
        }
        out.extend(c.finish(Vec::new(), Vec::new()));
        assert_eq!(out.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0, 1, 2]);
        let calls = host.submissions.lock().unwrap().clone();
        assert!(
            calls.iter().any(|call| call.len() > 1),
            "{calls:?}: no two chunks shared a submission"
        );
    }

    #[test]
    fn a_submission_that_was_not_waited_for_does_not_free_its_staging_at_once() {
        let host = fake(false);
        host.waited.store(false, Ordering::SeqCst);
        let mut c = chunker(&host, 10);
        c.note(10);
        let out = c.finish(vec![(1, 0, 0)], Vec::new());
        assert_eq!(out, vec![(1, 0, 0)]);
        let reset = host.reset.lock().unwrap().clone();
        assert_eq!(reset.len(), 1);
        assert!(
            !reset[0].1,
            "a list was reset as if its fence had been reached"
        );
    }

    #[test]
    fn a_list_that_cannot_be_made_does_not_stop_the_pass_and_does_not_panic() {
        let host = fake(false);
        // The first list is made; no other can be.
        host.make_until.store(1, Ordering::SeqCst);
        let mut c = chunker(&host, 10);
        let mut publish: Vec<Slot> = Vec::new();
        let mut got = Vec::new();
        for i in 0..5u32 {
            if c.full() {
                got.extend(c.rotate(&mut publish, &mut Vec::new()));
            }
            c.note(10);
            publish.push((i, 0, 0));
        }
        // The slots stayed with the open chunk, which is one list, one submission.
        assert!(got.is_empty());
        assert_eq!(publish.len(), 5);
        assert!(!c.full(), "no more chunks are cut once no list can be had");
        got.extend(c.finish(publish, Vec::new()));
        assert_eq!(got.len(), 5);
        assert_eq!(host.submissions.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_rotation_that_has_no_list_yet_waits_for_one_before_it_seals() {
        let host = fake(true);
        host.make_until.store(2, Ordering::SeqCst);
        let mut c = chunker(&host, 10);
        let mut publish: Vec<Slot> = Vec::new();
        let mut got = Vec::new();
        for i in 0..6u32 {
            if c.full() {
                got.extend(c.rotate(&mut publish, &mut Vec::new()));
            }
            c.note(10);
            publish.push((i, 0, 0));
        }
        got.extend(c.finish(publish, Vec::new()));
        // Two lists for six chunks: each rotation waited for the one with the thread, none panicked, none was lost.
        assert_eq!(
            got.iter().map(|s| s.0).collect::<Vec<_>>(),
            (0..6).collect::<Vec<_>>()
        );
        assert_eq!(host.made.load(Ordering::SeqCst), 2);
        assert!(c.summary().ring_wait_ms > 0.0);
    }

    #[test]
    fn a_submission_that_panics_is_a_failure_the_pass_says_and_the_thread_goes_on() {
        let host = fake(false);
        let driver: Arc<dyn Driver<u32>> = host.clone();
        let tx = spawn(driver.clone(), "test-chunks");
        host.panic_next.store(true, Ordering::SeqCst);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut c = Chunker::new(10, Vec::new(), driver.clone(), tx.clone()).unwrap();
            c.note(10);
            c.finish(vec![(1, 0, 0)], Vec::new());
        }));
        assert!(
            failed.is_err(),
            "the pass went on as if the submission had run"
        );
        // The thread is alive: the next bake is served.
        let mut c = Chunker::new(10, Vec::new(), driver, tx).unwrap();
        c.note(10);
        assert_eq!(c.finish(vec![(2, 0, 0)], Vec::new()), vec![(2, 0, 0)]);
    }

    #[test]
    fn a_chunk_that_never_comes_back_ends_the_wait_with_a_failure() {
        let host = fake(true);
        // (Far longer than a timer's granularity on a busy machine: the wait gives up at its first poll.)
        host.delay_ms.store(400, Ordering::SeqCst);
        let mut c = chunker(&host, 10);
        c.poll = Duration::from_millis(10);
        c.limit = Duration::from_millis(5);
        c.note(10);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.finish(vec![(1, 0, 0)], Vec::new());
        }));
        assert!(
            failed.is_err(),
            "a 20 ms submission was waited for past a 5 ms limit"
        );
    }

    #[test]
    fn a_thread_that_is_gone_is_a_failure_at_the_send() {
        let host = fake(false);
        let driver: Arc<dyn Driver<u32>> = host.clone();
        // A sender whose receiver is dropped at once.
        let (tx, rx) = channel();
        drop(rx);
        let mut c = Chunker::new(10, Vec::new(), driver, tx).unwrap();
        c.note(10);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.finish(vec![(1, 0, 0)], Vec::new());
        }));
        assert!(failed.is_err());
    }

    #[test]
    fn the_nowait_switch_reads_its_text() {
        assert!(!no_wait_of(None));
        assert!(!no_wait_of(Some("")));
        assert!(!no_wait_of(Some("0")));
        assert!(!no_wait_of(Some("yes")));
        assert!(no_wait_of(Some("1")));
        assert!(no_wait_of(Some(" ON ")));
    }

    /// Ordering for `VICTORY_BAKE_NOWAIT`: the slots of a chunk come out when its submission is on the queue (before
    /// the card has been waited for), but its list is reset only after the thread has waited for the submission's
    /// number, and the list is not lost.
    #[test]
    fn a_chunk_is_published_when_it_is_on_the_queue_and_its_list_is_reset_only_after_the_card_was_waited_for() {
        let host = fake(false);
        host.ordered.store(7, Ordering::SeqCst);
        // The card takes 300 ms: far longer than the pass needs to see the answer.
        host.wait_ms.store(300, Ordering::SeqCst);
        let mut c = chunker(&host, 1000);
        c.note(10);
        let began = Instant::now();
        let out = c.finish(vec![(5, 1, 2), (6, 1, 2)], Vec::new());
        let took = began.elapsed();
        assert_eq!(out, vec![(5, 1, 2), (6, 1, 2)]);
        assert!(took < Duration::from_millis(250), "the pass waited {took:?} for a card that takes 300 ms");
        // Nothing was reset when the slots came out: the card had not been waited for.
        assert!(host.reset.lock().unwrap().is_empty(), "a list was reset before the card was waited for");
        let s = c.summary();
        assert_eq!(s.unwaited, 1);
        // (The pass is gone: the answer with the list has nobody to go to.)
        drop(c);
        // The pass is over: the list comes back to the host's stash after the wait and the reset.
        for _ in 0..400 {
            if !host.stashed.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let events = host.events.lock().unwrap().clone();
        assert_eq!(events, vec!["s1".to_string(), "w".to_string(), "r0".to_string()], "{events:?}");
        assert_eq!(*host.waits.lock().unwrap(), vec![7]);
        assert_eq!(host.reset.lock().unwrap().clone(), vec![(0, true)]);
        assert_eq!(*host.stashed.lock().unwrap(), vec![0]);
    }

    /// With the card behind (each wait 15 ms) a long pass never has more lists than the ring, a list is submitted
    /// again only after it was waited for and reset, and every slot comes out once and in order.
    #[test]
    fn a_pass_in_nowait_mode_reuses_only_lists_that_were_waited_for() {
        let host = fake(false);
        host.ordered.store(3, Ordering::SeqCst);
        host.wait_ms.store(15, Ordering::SeqCst);
        let mut c = chunker(&host, 100);
        let mut publish: Vec<Slot> = Vec::new();
        let mut got = Vec::new();
        let mut want = Vec::new();
        for i in 0..40u32 {
            if c.full() {
                got.extend(c.rotate(&mut publish, &mut Vec::new()));
            }
            c.note(30);
            publish.push((i, 0, 0));
            want.push(i);
        }
        got.extend(c.finish(publish, Vec::new()));
        assert_eq!(got.iter().map(|s| s.0).collect::<Vec<_>>(), want);
        // RING lists made at most, however many chunks.
        assert!(host.made.load(Ordering::SeqCst) <= RING, "{} lists made", host.made.load(Ordering::SeqCst));
        let made = host.made.load(Ordering::SeqCst);
        // Every list is reset after its submission and before it is submitted again: of the events of one list's number
        // (the fake says `s<count>` of lists, so the check is on the totals): a submission of k lists is followed by k
        // resets before the (k + 1)-th list-submission beyond the ring could happen. In sum: at any time the lists
        // submitted and not yet reset are at most RING - 1 (one is the pass's own).
        let events = host.events.lock().unwrap().clone();
        let mut out = 0usize;
        let mut most = 0usize;
        for e in &events {
            if let Some(n) = e.strip_prefix('s') {
                out += n.parse::<usize>().unwrap();
                most = most.max(out);
            } else if e.starts_with('r') {
                out -= 1;
            }
        }
        // (The last chunk is sealed with no list after it: all RING lists can be with the thread at the end.)
        assert!(most <= RING, "{most} lists were with the card at once: {events:?}");
        // The lists that were with the thread at the end come back through the stash or are in the chunker.
        for _ in 0..400 {
            if host.stashed.lock().unwrap().len() + c.ring.free.len() + usize::from(c.cur.is_some()) >= made {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
            c.drain();
        }
        c.drain();
        let stashed = host.stashed.lock().unwrap().len();
        let mine = c.into_lists().len();
        assert_eq!(stashed + mine, made, "a list was lost");
    }

    /// A ring of two lists in this mode still gets through: the pass waits for a list that the thread gives back after
    /// the card was waited for.
    #[test]
    fn a_ring_of_two_lists_in_nowait_mode_gets_through() {
        let host = fake(false);
        host.ordered.store(9, Ordering::SeqCst);
        host.wait_ms.store(10, Ordering::SeqCst);
        host.make_until.store(2, Ordering::SeqCst);
        let mut c = chunker(&host, 10);
        let mut publish: Vec<Slot> = Vec::new();
        let mut got = Vec::new();
        for i in 0..6u32 {
            if c.full() {
                got.extend(c.rotate(&mut publish, &mut Vec::new()));
            }
            c.note(10);
            publish.push((i, 0, 0));
        }
        got.extend(c.finish(publish, Vec::new()));
        assert_eq!(got.iter().map(|s| s.0).collect::<Vec<_>>(), (0..6).collect::<Vec<_>>());
        assert_eq!(host.made.load(Ordering::SeqCst), 2);
    }
    /// The rounds of a sharded pass (`VICTORY_BAKE_SHARDS`): each round's lists are sealed in shard order, the slots of a
    /// round come out only after the fence of the chunk that holds their copy, once, in the order the chunks were sealed,
    /// and the ring is as wide as the rounds need and no wider.
    #[test]
    fn the_lists_of_a_round_are_sealed_in_shard_order_and_their_slots_come_out_after_their_fences() {
        let host = fake(true);
        let mut c = chunker(&host, 10_000);
        c.widen(4);
        // (The pass's own list records nothing in a sharded pass: the fake says a list numbered 99 has no work.)
        c.cur = Some(99);
        let mut got = Vec::new();
        for round in 0..6u32 {
            let lists = c.take_shard_lists(4);
            assert_eq!(lists.len(), 4, "round {round}");
            for (shard, list) in lists.into_iter().enumerate() {
                c.seal_shard(list, 10, 5, vec![(round * 4 + shard as u32, 0, 0)], Vec::new());
            }
            got.extend(c.round_sealed());
            // Out only what the fake has submitted (it records a submission before it answers).
            let submitted: usize = host.submissions.lock().unwrap().iter().map(Vec::len).sum();
            assert!(got.len() <= submitted, "{} slots out, {submitted} chunks submitted", got.len());
        }
        got.extend(c.finish(Vec::new(), Vec::new()));
        assert_eq!(got.iter().map(|s| s.0).collect::<Vec<_>>(), (0..24).collect::<Vec<_>>());
        let s = c.summary();
        assert_eq!(s.chunks, 24);
        assert_eq!(s.published_early + s.published_late, 24);
        // Every list went to the card and was reset after its fence; the ring made no more than it was widened to.
        let submitted: usize = host.submissions.lock().unwrap().iter().map(Vec::len).sum();
        assert_eq!(submitted, 24);
        assert_eq!(host.reset.lock().unwrap().len(), 24);
        assert!(host.made.load(Ordering::SeqCst) <= RING + 8, "{} lists", host.made.load(Ordering::SeqCst));
        // The chunks of one round go to the card in shard order: the lists of a submission are in the order they were sealed.
        let calls = host.submissions.lock().unwrap().clone();
        let order: Vec<u32> = calls.iter().flatten().copied().collect();
        assert_eq!(order.len(), 24);
        // (A list is made once and sealed many times, so the numbers repeat: what is fixed is that the same list never
        // appears twice in one submission, because a list goes to the thread only after it came back.)
        for call in &calls {
            let mut sorted = call.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), call.len(), "a list twice in a submission: {call:?}");
        }
    }

    #[test]
    fn a_shard_with_nothing_for_the_card_goes_back_to_the_ring_and_its_slots_wait_for_a_settle() {
        let host = fake(false);
        let mut c = chunker(&host, 10_000);
        c.cur = Some(99);
        // The fake says a list numbered 99 has no work.
        c.seal_shard(99, 0, 1, vec![(7, 1, 2)], Vec::new());
        c.seal_shard(99, 0, 1, Vec::new(), Vec::new());
        let out = c.finish(Vec::new(), Vec::new());
        assert_eq!(out, vec![(7, 1, 2)]);
        assert_eq!(host.settled.load(Ordering::SeqCst), 1);
        assert!(host.submissions.lock().unwrap().is_empty());
    }

    #[test]
    fn a_round_that_cannot_get_all_its_lists_takes_the_ones_there_are_and_none_when_there_is_none() {
        let host = fake(false);
        host.make_until.store(2, Ordering::SeqCst);
        let mut c = chunker(&host, 10_000);
        c.widen(4);
        // One list is the pass's own (made by `new`); one more can be made.
        let lists = c.take_shard_lists(4);
        assert_eq!(lists.len(), 1);
        assert!(c.take_shard_lists(3).is_empty());
    }
}

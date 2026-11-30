//! STALE42: copies in the card's memory of title memory that is a mapped view, with the title writing the same pages
//! through ANOTHER view of the section (its alias, guarded with the first) and our landings putting what shaders wrote in
//! through a third (our own, beside the guards, `crate::inplace::beside`). A host copy of a range that no flight holds
//! must hold what title memory holds after a refresh of the range (the invariant `VICTORY_REFRESH_CHECK` looks at in the
//! game: the first bytes of each 64 KiB block, three refreshes in a row).
//!
//! Two tests:
//! - [`schedules_of_the_steps_of_a_flight_hold_title_memory`]: ONE thread plays the steps of the title, of a flight's
//!   landing (each job's bytes into title memory and its notes at the flush are separate steps, in any order with the
//!   rest) and of the refreshes, in seeded random orders: the same seed is the same order, and the check after each
//!   refresh is exact.
//! - [`alias_writers_landings_and_refreshes_never_lose_a_write`]: the same on threads (two writers, a landing thread,
//!   the refreshing thread), and the check is a floor: a write that was done when a refresh began is held by the copy
//!   when it ends, or something later is.
//!
//! Both run ALONE in a process of their own ([`alone`]): they end and begin the process-wide standing asking at every step.
//!
//! `VICTORY_ALIAS_SEEDS` (default 6) and `VICTORY_ALIAS_STEPS` (default 2500) size the first, `VICTORY_TEST_ROUNDS`
//! (default 150) the second; `VICTORY_ALIAS_BASE` moves the seeds of both (the CI loop gives each run its own).
//!
//! Each runs a second time with the lane ACTING (LANE9 stage 2, `VICTORY_DIRTY_LANE=2` forced on the thread that refreshes, the
//! driven page mode): the submission then begins with the front flush of the lane (the spans a copy's record says clean and
//! covered are left out of it and are NOT refreshed by the steps, which find them among what is ahead), and the checks after
//! the refresh are the same: a copy that skipped what the title wrote through any view fails them.

use super::{Carded, Random, memory};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
};

const BLOCK: usize = 64 << 10;

/// Runs `body` (the test `name` of this module) ALONE IN A PROCESS OF ITS OWN: the test program is started again with this one
/// test selected, and the parent fails with the child's output if it did not report `1 passed`, or kills it after five minutes.
///
/// Why (FLAKY9): these tests call `ask_once` and `ask_once_end` at every step, from several threads, and the standing asking
/// they make and end is the PROCESS's (`watch`'s journal: `kept`, `ahead`), as are the views they register
/// (`title_memory_section`, `title_memory_remapped`) and the CPU of the runner (two writers and a landing thread spin).
/// [`super::ONE`] serialised only the host refresh tests (it is now the one lock of all the tests that ask, but these tests hold
/// the standing asking for minutes), so every test of the suite that looks at the standing asking (`shadow::refresh1_tests`,
/// `watch`) or is timed (`host::sendq`) ran beside them, under their CPU: in four runs of integ46, each had a different test
/// of the suite fail once. Nothing in these tests needs the others' company.
fn alone(name: &str, body: fn()) {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    const KEY: &str = "VICTORY_TEST_ALONE";
    if std::env::var_os(KEY).is_some_and(|v| v == name) {
        return body();
    }
    let path = module_path!()
        .split_once("::")
        .map_or(module_path!(), |(_, rest)| rest);
    let mut child = Command::new(std::env::current_exe().expect("the test program's path"))
        .args([
            format!("{path}::{name}").as_str(),
            "--exact",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(KEY, name)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the test program starts again");
    fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut bytes);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        })
    }
    let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
    let limit = Instant::now() + Duration::from_secs(300);
    let status = loop {
        match child.try_wait().expect("the test program is waited for") {
            Some(status) => break Some(status),
            None if Instant::now() > limit => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let (out, err) = (
        out.join().unwrap_or_default(),
        err.join().unwrap_or_default(),
    );
    let passed = status.is_some_and(|s| s.success()) && out.contains("1 passed");
    let how = if status.is_none() {
        String::from("killed after 300 s")
    } else {
        format!("{status:?}")
    };
    assert!(
        passed,
        "{name} alone: {how}
{out}
{err}"
    );
}

fn env_number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// A section of `len` bytes shown at two addresses (the first the copies' title address, the second the alias the title
/// writes through), told to the records as the runtime tells of its views.
pub(super) fn many_views(len: usize, aliases: usize) -> Vec<usize> {
    // SAFETY: plain mappings of our own, never given back.
    unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            len as u32,
            std::ptr::null(),
        );
        crate::title_memory_section(section as usize, len as u64, true);
        let mut views = vec![0usize; 1 + aliases];
        for view in views.iter_mut() {
            *view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            assert_ne!(*view, 0);
            crate::title_memory_remapped(*view, len);
            crate::title_memory_view(*view, len, section as usize, 0);
        }
        views
    }
}

/// [`submission`], and a title copy of `bytes` to `dst` made after the asking and before the refreshes, as
/// `Host::run_deferred` makes one (`Step::Copy`).
fn submission_with(
    ranges: &[(Arc<Shadow>, usize, usize)],
    flushes: usize,
    copy: Option<(usize, &[u8])>,
) {
    let _one = super::ONE.lock().unwrap_or_else(|e| e.into_inner());
    let asked: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| !r.0.unwatched())
        .map(|r| (r.1, r.1 + r.2))
        .collect();
    crate::watch::ask_once(&asked);
    let mut batch = super::Batch::default();
    let mut pass = None;
    if crate::dirtylane::acting() && crate::dirtylane::stage3() {
        // The front flush as the pass over the steps makes it, the lane deciding by copy number: the title copy of the steps is
        // among what the submission writes (`Pass::written`), and a copy left out whole has what is ahead as the hull of its
        // refreshes, which the steps below find by the copy's number.
        pass = Some(super::front_by_pass(
            &mut batch,
            ranges,
            copy.map(|(dst, bytes)| (dst, bytes.len())),
        ));
    } else if crate::dirtylane::acting() {
        // The front flush of the submission, as `refresh_front_skipping` makes it: everything the steps refresh is put among
        // what is ahead, the lane leaves out the spans its records say hold nothing new, and the title copy of the steps
        // is among what the submission writes.
        let spans: Vec<_> = ranges
            .iter()
            .map(|(shadow, at, len)| (shadow.clone(), *at, *at + *len))
            .collect();
        for (shadow, from, to) in &spans {
            batch.put_ahead(Arc::as_ptr(shadow) as usize, *from, *to);
        }
        batch.front = true;
        batch.front_written = copy
            .map(|(dst, bytes)| vec![(dst, dst + bytes.len())])
            .unwrap_or_default();
        batch.front_go(spans, Vec::new(), None, false);
    }
    if let Some((dst, bytes)) = copy {
        batch.title_written_at(dst, bytes.len());
        crate::host::copy_mapped(dst as *mut u8, bytes.as_ptr(), bytes.len(), true);
        crate::watch::wrote(dst, bytes.len());
        crate::shadow::send_copied(dst, bytes.len());
    }
    for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
        for (shadow, at, len) in part {
            super::add_step(&mut batch, pass.as_ref(), shadow, *at, *len);
        }
        batch.flush();
    }
    crate::watch::ask_once_end();
}

/// The copies of one title memory.
struct Shared {
    g: usize,
    /// The other views of the section (the title's aliases).
    a: Vec<usize>,
    len: usize,
    carded: [Carded; 2],
    plains: Vec<(Arc<Shadow>, usize, usize, usize)>,
}

/// One flight of a copy: what is landed of it so far, and the notes of the jobs that are landed and not yet flushed.
struct Flight {
    ranges: Vec<(usize, usize)>,
    value: u32,
    /// The card's bytes as fetched, the send they are behind, and the jobs (pieces of 64 KiB, three to a job) not landed.
    fetched: Option<(u64, Vec<u8>, Vec<Vec<(usize, usize)>>)>,
    open: Vec<crate::land::Notes>,
}

impl Shared {
    fn new(len: usize, aliases: usize) -> Shared {
        let mut views = many_views(len, aliases);
        let g = views.remove(0);
        let a = views;
        let carded = [
            Carded::new(g, len, 3),
            Carded::new(g + 4 * BLOCK + 1000, len - 6 * BLOCK - 4, 5),
        ];
        let plains = [
            (700, len - 9000),
            (3 * BLOCK + 17, len / 2),
            (BLOCK / 2, 6 * BLOCK + 3),
        ]
        .into_iter()
        .map(|(from, n)| {
            let data = memory(n);
            (
                Shadow::unbacked((g + from) as u64, data, n as u64, false),
                g + from,
                n,
                data as usize,
            )
        })
        .collect();
        Shared {
            g,
            a,
            len,
            carded,
            plains,
        }
    }

    /// A flight of copy `which`: its ranges are declared, its shaders' bytes are on the card.
    fn declare(&self, which: usize, random: &mut Random, value: u32) -> Flight {
        let c = &self.carded[which];
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let first = random.below(6) * BLOCK / 2;
        for k in 0..2 {
            let from = first + k * 9 * BLOCK + 4 * random.below(9000);
            let to = (from + 4 * (1 + random.below(7 * BLOCK / 4))).min(c.len);
            if from < to {
                ranges.push((from, to));
            }
        }
        for &(from, to) in &ranges {
            c.shadow.writing(c.start + from, to - from);
        }
        {
            let mut card = c.card.lock().unwrap();
            for &(from, to) in &ranges {
                for at in (from..to).filter(|at| (c.start - self.g + at) % 32 == 4 * c.class) {
                    card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        c.flying.store(true, Ordering::Release);
        Flight {
            ranges,
            value,
            fetched: None,
            open: Vec::new(),
        }
    }

    /// The card's bytes of the flight are fetched (once).
    fn fetch(&self, which: usize, flight: &mut Flight) {
        if flight.fetched.is_some() {
            return;
        }
        let c = &self.carded[which];
        let (after, now) = {
            let card = c.card.lock().unwrap();
            (card.0, card.2.clone())
        };
        let mut pieces = Vec::new();
        for &(from, to) in &flight.ranges {
            let mut at = from;
            while at < to {
                let next = ((c.start + at) / BLOCK * BLOCK + BLOCK - c.start).min(to);
                pieces.push((at, next));
                at = next;
            }
        }
        let jobs = pieces.chunks(3).map(<[_]>::to_vec).collect();
        flight.fetched = Some((after, now, jobs));
    }

    /// The next job of the flight puts its pieces into title memory (beside the guards); its notes wait for the flush.
    fn land_job(&self, which: usize, flight: &mut Flight) -> Option<Vec<(usize, usize)>> {
        self.fetch(which, flight);
        let c = &self.carded[which];
        let (after, now, jobs) = flight.fetched.as_mut().unwrap();
        if jobs.is_empty() {
            return None;
        }
        let job = jobs.remove(0);
        let pieces: Vec<(usize, usize, usize)> = job
            .iter()
            .map(|&(a, b)| (a, b, now.as_ptr() as usize + a))
            .collect();
        let mut notes = crate::land::Notes::default();
        // SAFETY: the bytes of `now`, which stay until the flight is done; each piece once.
        unsafe { c.shadow.land_card(&pieces, *after, &mut notes) };
        flight.open.push(notes);
        Some(job)
    }

    /// Everything of the flight lands, is flushed, and its ranges are done with.
    fn finish(&self, which: usize, mut flight: Flight) {
        while self.land_job(which, &mut flight).is_some() {}
        for mut notes in flight.open.drain(..) {
            notes.flush_with(true, 0);
        }
        let c = &self.carded[which];
        let (after, _, _) = flight.fetched.take().expect("fetched");
        let done: Vec<_> = flight
            .ranges
            .iter()
            .map(|&(a, b)| (c.start + a, c.start + b))
            .collect();
        c.shadow.copy_back_done(&done);
        c.card.lock().unwrap().1 = after;
        c.flying.store(false, Ordering::Release);
    }

    /// One submission as the lane makes it: ranges of the copies, often the same part, all of them or a piece; and what
    /// `check` finds of the copies of the ranges in the pages that no flight held when it began (`held`, per range, per
    /// 4 KiB page of its title addresses).
    fn refresh(
        &self,
        random: &mut Random,
        copy: bool,
        check: impl Fn(&Shared, &[(Arc<Shadow>, usize, usize)], &[Vec<bool>]) -> Option<String>,
    ) -> Option<String> {
        use super::super::merge_under_try_first;
        if random.below(2) == 1 {
            let spans: Vec<_> = self
                .carded
                .iter()
                .filter(|c| c.shadow.writes_pending())
                .map(|c| (c.shadow.clone(), c.start, c.start + c.len))
                .collect();
            let mut runs = usize::MAX;
            // (Copies that need their flights settled first are left, as the lane would settle them.)
            let _ = merge_under_try_first(spans, &mut runs);
        } else {
            for c in &self.carded {
                if c.shadow.writes_pending() {
                    let mut runs = usize::MAX;
                    let _ = c.shadow.merge_under_writes(c.start, c.len, &mut runs);
                }
            }
        }
        let mut ranges = Vec::new();
        for (shadow, start, len) in self
            .carded
            .iter()
            .map(|c| (&c.shadow, c.start, c.len))
            .chain(self.plains.iter().map(|p| (&p.0, p.1, p.2)))
        {
            let (from, n) = match random.below(3) {
                0 => (0, len),
                1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                _ => {
                    let from = random.below(len / 4) * 4;
                    (
                        from,
                        (4 + random.below((len - from) / 4) * 4).min(len - from),
                    )
                }
            };
            ranges.push((shadow.clone(), start + from, n));
        }
        // Which 4 KiB pages a flight holds, before the submission: none is declared during it, and the landing only lets go.
        let held: Vec<Vec<bool>> = ranges
            .iter()
            .map(|(_, at, n)| {
                // (Held by any copy's flight: what a landing has put into title memory and not yet noted is in flux
                // for every copy, by design: the note comes after the bytes, and the title is told after the note.)
                (at / 4096..(at + n).div_ceil(4096))
                    .map(|page| {
                        self.carded
                            .iter()
                            .any(|c| c.shadow.writes_pending_in(page * 4096, page * 4096 + 4096))
                    })
                    .collect()
            })
            .collect();
        // A title copy at submission (`Step::Copy`) into pages no flight holds, through the alias.
        let mut step = None;
        if copy && random.below(10) < 4 {
            let n = 4 * (1 + random.below(3 * BLOCK / 4));
            let at = 4 * random.below((self.len - n) / 4);
            if !self
                .carded
                .iter()
                .any(|c| c.shadow.writes_pending_in(self.g + at, self.g + at + n))
            {
                let bytes: Vec<u8> = (0..n).map(|_| random.below(256) as u8).collect();
                step = Some((self.a[random.below(self.a.len())] + at, bytes));
            }
        }
        submission_with(
            &ranges,
            1 + random.below(3),
            step.as_ref().map(|(dst, bytes)| (*dst, bytes.as_slice())),
        );
        let found = check(self, &ranges, &held);
        self.carded.iter().for_each(Carded::send);
        found
    }

    /// Where a copy's title address starts and its bytes are.
    fn data_of(&self, shadow: &Arc<Shadow>) -> (usize, usize) {
        for c in &self.carded {
            if Arc::ptr_eq(&c.shadow, shadow) {
                return (c.start, c.data);
            }
        }
        for p in &self.plains {
            if Arc::ptr_eq(&p.0, shadow) {
                return (p.1, p.3);
            }
        }
        unreachable!("a copy of the world")
    }

    /// The first dword of the refreshed ranges, in the pages no flight held, for which `wrong(address, copy, title)` is
    /// true, said.
    fn find(
        &self,
        ranges: &[(Arc<Shadow>, usize, usize)],
        held: &[Vec<bool>],
        wrong: impl Fn(usize, u32, u32) -> bool,
    ) -> Option<String> {
        for ((shadow, at, n), held) in ranges.iter().zip(held) {
            let (start, data) = self.data_of(shadow);
            for (k, page) in (at / 4096..(at + n).div_ceil(4096)).enumerate() {
                if held[k] {
                    continue;
                }
                let (lo, hi) = ((page * 4096).max(*at), ((page + 1) * 4096).min(at + n));
                let mut word = lo.next_multiple_of(4);
                while word + 4 <= hi {
                    // SAFETY: inside the copy and inside title memory.
                    let (copy, title) = unsafe {
                        (
                            ((data + word - start) as *const u32).read_unaligned(),
                            (word as *const u32).read_volatile(),
                        )
                    };
                    if wrong(word, copy, title) {
                        return Some(format!(
                            "copy {:#x}+{:#x}: at {word:#x} (offset {:#x} of the section, {:#x} of the copy, the dword {} of its 32 bytes) the copy holds {copy}, title memory {title}",
                            start,
                            shadow.span().1,
                            word - self.g,
                            word - start,
                            (word - self.g) % 32 / 4
                        ));
                    }
                    word += 4;
                }
            }
        }
        None
    }
}

fn say(log: &mut std::collections::VecDeque<String>, text: String) {
    if log.len() == 16 {
        log.pop_front();
    }
    log.push_back(text);
}

/// One thread plays the title's writes (through the alias or the first view), the landing of flights (each job's bytes
/// into title memory and its notes are separate steps), the done-with of a flight's ranges and the refreshes, in orders
/// that depend on the seed alone; after every refresh each copy holds title memory in the pages no flight holds.
#[test]
fn schedules_of_the_steps_of_a_flight_hold_title_memory() {
    alone(
        "schedules_of_the_steps_of_a_flight_hold_title_memory",
        schedules_body,
    );
}

/// The same with the lane driven by the pages written acting on the front flush of each submission.
#[test]
fn schedules_of_the_steps_of_a_flight_hold_title_memory_when_the_lane_acts() {
    alone(
        "schedules_of_the_steps_of_a_flight_hold_title_memory_when_the_lane_acts",
        schedules_acting_body,
    );
}

/// The same with the lane deciding by copy number (stage 3), the front flush made from the pass over the steps.
#[test]
fn schedules_of_the_steps_of_a_flight_hold_title_memory_when_the_lane_acts_by_copy_number() {
    alone(
        "schedules_of_the_steps_of_a_flight_hold_title_memory_when_the_lane_acts_by_copy_number",
        schedules_acting3_body,
    );
}

fn schedules_body() {
    schedules_with(false, false);
}

fn schedules_acting_body() {
    schedules_with(true, false);
}

fn schedules_acting3_body() {
    schedules_with(true, true);
}

/// The lane acts on this thread (no audit: the audit is tested on its own), in the driven page mode and with the refreshes
/// done on this thread; undone by [`Acting`]'s drop.
struct Acting;

impl Acting {
    fn on(stage3: bool) -> Acting {
        crate::dirtylane::force_acting(Some(0));
        if stage3 {
            crate::dirtylane::force_stage3();
        }
        crate::pagedrive::force_mode(Some(2));
        crate::refresh1::force_inline(Some(u64::MAX));
        Acting
    }
}

impl Drop for Acting {
    fn drop(&mut self) {
        crate::dirtylane::force_acting(None);
        crate::pagedrive::force_mode(None);
        crate::refresh1::force_inline(None);
    }
}

fn schedules_with(acting: bool, stage3: bool) {
    assert!(crate::safecopy::on());
    let _acting = acting.then(|| Acting::on(stage3));
    let left_out_before = crate::dirtylane::acted_totals().0;
    let (seeds, steps, base) = (
        env_number("VICTORY_ALIAS_SEEDS", 6),
        env_number("VICTORY_ALIAS_STEPS", 2500) as usize,
        env_number("VICTORY_ALIAS_BASE", 0),
    );
    for seed in base + 1..=base + seeds {
        let world = Shared::new(24 * BLOCK, [1, 3, 20][seed as usize % 3]);
        let mut random = Random(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x1234_5678_9ABC_DEF1));
        let mut flights: [Option<Flight>; 2] = [None, None];
        let mut writes = 0u32;
        let mut log: std::collections::VecDeque<String> = Default::default();
        for step in 0..steps {
            let which = random.below(2);
            match random.below(100) {
                0..=29 => {
                    let via_alias = random.below(10) < 8;
                    for _ in 0..1 + random.below(4) {
                        writes += 1;
                        let at = random.below(world.len / 32) * 32 + 4 * (1 + random.below(2));
                        let base = if via_alias {
                            world.a[random.below(world.a.len())]
                        } else {
                            world.g
                        };
                        // SAFETY: a dword of the view.
                        unsafe { ((base + at) as *mut u32).write_volatile(writes) };
                        say(
                            &mut log,
                            format!(
                                "title wrote {at:#x} = {writes} through the {}",
                                if via_alias { "alias" } else { "first view" }
                            ),
                        );
                    }
                }
                30..=39 => {
                    if flights[which].is_none() {
                        writes += 1;
                        let flight = world.declare(which, &mut random, writes);
                        say(
                            &mut log,
                            format!(
                                "copy {which}: flight declared {:x?} value {writes}",
                                flight.ranges
                            ),
                        );
                        flights[which] = Some(flight);
                    }
                }
                40..=54 => {
                    if let Some(flight) = flights[which].as_mut() {
                        let job = world.land_job(which, flight);
                        say(
                            &mut log,
                            format!(
                                "copy {which}: job landed {job:x?}, {} open",
                                flight.open.len()
                            ),
                        );
                    }
                }
                55..=69 => {
                    if let Some(flight) = flights[which].as_mut()
                        && !flight.open.is_empty()
                    {
                        let k = random.below(flight.open.len());
                        flight.open.remove(k).flush_with(true, 0);
                        say(&mut log, format!("copy {which}: notes of a job flushed"));
                    }
                }
                70..=77 => {
                    if let Some(flight) = flights[which].take() {
                        world.finish(which, flight);
                        say(&mut log, format!("copy {which}: flight done"));
                    }
                }
                _ => {
                    say(&mut log, "refresh".to_string());
                    if let Some(found) = world.refresh(&mut random, true, |w, ranges, held| {
                        w.find(ranges, held, |_, copy, title| copy != title)
                    }) {
                        panic!(
                            "seed {seed}, step {step}: {found}\nthe last steps:\n  {}",
                            log.iter().cloned().collect::<Vec<_>>().join("\n  ")
                        );
                    }
                }
            }
        }
        for which in 0..2 {
            if let Some(flight) = flights[which].take() {
                world.finish(which, flight);
            }
        }
        if let Some(found) = world.refresh(&mut random, true, |w, ranges, held| {
            w.find(ranges, held, |_, copy, title| copy != title)
        }) {
            panic!(
                "seed {seed}, at the end: {found}\nthe last steps:\n  {}",
                log.iter().cloned().collect::<Vec<_>>().join("\n  ")
            );
        }
        if acting {
            // Nothing is written and no flight is in the air: a second submission finds the copies clean and the lane leaves out
            // what it holds, and the copies must hold title memory still.
            if let Some(found) = world.refresh(&mut random, false, |w, ranges, held| {
                w.find(ranges, held, |_, copy, title| copy != title)
            }) {
                panic!("seed {seed}, a second submission with nothing written: {found}");
            }
        }
    }
    if acting {
        assert!(
            crate::dirtylane::acted_totals().0 > left_out_before,
            "the lane never left a span out: the test proves nothing"
        );
    }
}

/// The title writes through the alias on two threads, flights land on a third, and the submitting thread refreshes:
/// a write that was done before a refresh began is held by every copy of a range no flight holds, when it ends (or
/// something later is).
#[test]
fn alias_writers_landings_and_refreshes_never_lose_a_write() {
    alone(
        "alias_writers_landings_and_refreshes_never_lose_a_write",
        writers_body,
    );
}

/// The same with the lane driven by the pages written acting on the front flush of each submission.
#[test]
fn alias_writers_landings_and_refreshes_never_lose_a_write_when_the_lane_acts() {
    alone(
        "alias_writers_landings_and_refreshes_never_lose_a_write_when_the_lane_acts",
        writers_acting_body,
    );
}

/// The same with the lane deciding by copy number (stage 3), the front flush made from the pass over the steps.
#[test]
fn alias_writers_landings_and_refreshes_never_lose_a_write_when_the_lane_acts_by_copy_number() {
    alone(
        "alias_writers_landings_and_refreshes_never_lose_a_write_when_the_lane_acts_by_copy_number",
        writers_acting3_body,
    );
}

fn writers_body() {
    writers_with(false, false);
}

fn writers_acting_body() {
    writers_with(true, false);
}

fn writers_acting3_body() {
    writers_with(true, true);
}

fn writers_with(acting: bool, stage3: bool) {
    assert!(crate::safecopy::on());
    let _acting = acting.then(|| Acting::on(stage3));
    let (rounds, base) = (
        env_number("VICTORY_TEST_ROUNDS", 150) as usize,
        env_number("VICTORY_ALIAS_BASE", 0),
    );
    let world = Shared::new(24 * BLOCK, env_number("VICTORY_ALIAS_VIEWS", 3) as usize);
    let len = world.len;
    let (g, aliases) = (world.g, &world.a);
    // The last value each writer stored in each dword it owns, after the store.
    let floors: Vec<AtomicU32> = (0..len / 4).map(|_| AtomicU32::new(0)).collect();
    let stop = AtomicBool::new(false);
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let (fly, flights) = std::sync::mpsc::channel::<(usize, Flight)>();
    let mut lost = None;
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, floors) = (&stop, &floors);
            s.spawn(move || {
                let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111 + base);
                let mut value = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    for _ in 0..3 {
                        value += 1;
                        let at = random.below(len / 32) * 32 + 4 * (1 + t);
                        // The second writer sends one store in four through the first view.
                        let through = if t == 1 && random.below(4) == 0 {
                            g
                        } else {
                            aliases[random.below(aliases.len())]
                        };
                        // SAFETY: a dword of the view.
                        unsafe {
                            ((through + at) as *const AtomicU32)
                                .as_ref()
                                .unwrap()
                                .store(value, Ordering::Relaxed)
                        };
                        floors[at / 4].store(value, Ordering::Release);
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        // Lands the flights, a job at a time, each flushed at the end of the job, as the landing threads do.
        {
            let (world, stop) = (&world, &stop);
            s.spawn(move || {
                let _stop = Stop(stop);
                while let Ok((which, mut flight)) = flights.recv() {
                    while world.land_job(which, &mut flight).is_some() {
                        if let Some(mut notes) = flight.open.pop() {
                            notes.flush_with(true, 0);
                        }
                    }
                    world.finish(which, flight);
                }
            });
        }
        let _stop = Stop(&stop);
        let mut random = Random(0xABCD_EF01_2345_6789 ^ base.wrapping_mul(0x9E37_79B9));
        let mut value = 1u32;
        for round in 0..rounds {
            // What the writers had done before the refresh begins.
            let before: Vec<u32> = floors.iter().map(|f| f.load(Ordering::Acquire)).collect();
            let found = world.refresh(&mut random, false, |w, ranges, held| {
                w.find(ranges, held, |word, copy, _| {
                    let column = (word - w.g) % 32 / 4;
                    (column == 1 || column == 2) && copy < before[(word - w.g) / 4]
                })
            });
            if let Some(found) = found {
                lost = Some(format!(
                    "round {round}: a write done before the refresh began is not in the copy: {found}"
                ));
                break;
            }
            // The flights of this submission.
            for which in 0..2 {
                if world.carded[which].flying.load(Ordering::Acquire) {
                    continue;
                }
                value += 1;
                let flight = world.declare(which, &mut random, value);
                if fly.send((which, flight)).is_err() {
                    return;
                }
            }
            std::thread::yield_now();
        }
        // (Let the landing thread finish what it has.)
        drop(fly);
    });
    if let Some(lost) = lost {
        panic!("{lost}");
    }
    // (The writers never stop here, so every block is unpublished at every submission and the lane leaves out next to nothing:
    // that the lane leaves out what it should is the other tests'; here it must never leave out what a write was done in.)
}

//! MOSAIC10: where the bytes of an uploaded texture came from (`VICTORY_DS_PROVENANCE=1`, off by default; it only
//! reads and counts, nothing that is uploaded or written changes).
//!
//! The question (MOSAIC10): a face whose texture memory reads as noise at its upload, and still reads so at a forced
//! look 60 s later, with the card's copy equal to the memory. Is the noise what DirectStorage wrote there (a codec
//! missing or wrong, bytes left compressed), is it bytes that no DirectStorage request ever wrote (the title's own
//! decompression, a GPU write landed late, the last occupant's bytes), and does a one-shot bake of the ped's texture
//! (`draw.rs early_textures`, permanent for the run) sample it while it is noise?
//!
//! What it keeps, for the title's memory in blocks of 16 KiB: the last DirectStorage request that wrote the block
//! (when, its codec, whether it went to physical pages, the request's debug name, and the noise score of the bytes it
//! wrote, as BC1 and as BC7 blocks). At each upload from title memory (`texture::score_source`) the blocks under the
//! texture are looked up: the noisy sources' log line says which request wrote them last and how long before, or that
//! none did, and how many bakes ran since the source was found noisy when it is cleaned. One counters line says the
//! rest: requests by codec, writes announced (and the ones whose pages were shown at no address, which nothing could
//! announce), uploads by whether DirectStorage wrote their memory, textures uploaded again after a write.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// What `VICTORY_DS_PROVENANCE` says: on when set and not `0`. Read once.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DS_PROVENANCE").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

/// Bytes a block of the book stands for.
const BLOCK: usize = 16 << 10;
/// The most blocks kept; over it the book starts again (counted).
const MOST_BLOCKS: usize = 1 << 21;
/// The most uploaded addresses remembered.
const MOST_UPLOADS: usize = 1 << 19;
/// The most request names kept.
const MOST_NAMES: usize = 4096;
/// A texture of this many bytes or more is a big one (the face class starts at 700,416).
const BIG: usize = 512 << 10;
/// A noise score (in hundredths) from which a source is as noisy as random bytes (`mosaic::SUSPECT_SCORE`).
const NOISE: u8 = 46;
/// A score that was not made (too few block pairs).
const NONE: u8 = 255;

/// The kind of a request, 0 to 3, and with the BCPack format number in the bits above.
pub const RAW: u8 = 0;
pub const ZLIB: u8 = 1;
pub const BCPACK: u8 = 2;
pub const BOTH: u8 = 3;

/// The name of a codec byte.
fn codec_name(codec: u8) -> String {
    let base = ["raw", "zlib", "bcpack", "zlib+bcpack"][usize::from(codec & 3)];
    match codec >> 2 {
        0 => base.to_string(),
        bc => format!("{base}(bc{bc})"),
    }
}

#[derive(Clone, Copy)]
struct Block {
    /// Milliseconds since the start (`host::now_ms`) when the request finished.
    at_ms: u32,
    codec: u8,
    pages: bool,
    /// The noise score of the bytes written, in hundredths, read as BC1 and as BC7 blocks.
    s1: u8,
    s7: u8,
    name: u16,
}

#[derive(Clone, Copy)]
struct Cur {
    codec: u8,
    pages: bool,
    s1: u8,
    s7: u8,
    name: u16,
}

thread_local! {
    /// The request this thread is writing.
    static CUR: Cell<Cur> = const { Cell::new(Cur { codec: 0, pages: false, s1: NONE, s7: NONE, name: 0 }) };
}

/// What the book says of the memory under one upload.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    /// The blocks under the texture, and how many of them a request wrote.
    pub blocks: u32,
    pub written: u32,
    /// The youngest write: its age in ms at the upload, codec, destination kind, scores, name.
    pub youngest: Option<(u32, u8, bool, u8, u8, String)>,
    /// A request wrote the memory since the previous upload of this address (`None`: no previous one known).
    pub since_last_upload: Option<bool>,
}

#[derive(Clone, Copy)]
struct Open {
    bakes: u64,
    big: bool,
}

#[derive(Default)]
struct Book {
    blocks: HashMap<usize, Block>,
    uploads: HashMap<usize, u32>,
    open: HashMap<usize, Open>,
    names: Vec<String>,
    started_over: u64,
}

impl Book {
    fn name_id(&mut self, name: &str) -> u16 {
        if name.is_empty() {
            return 0;
        }
        if let Some(i) = self.names.iter().position(|n| n == name) {
            return (i + 1) as u16;
        }
        if self.names.len() >= MOST_NAMES {
            return 0;
        }
        self.names.push(name.to_string());
        self.names.len() as u16
    }

    fn name(&self, id: u16) -> String {
        match id {
            0 => String::new(),
            i => self
                .names
                .get(usize::from(i) - 1)
                .cloned()
                .unwrap_or_default(),
        }
    }

    /// A request wrote `[at, at + len)`.
    fn write(&mut self, at: usize, len: usize, block: Block) {
        if len == 0 {
            return;
        }
        if self.blocks.len() >= MOST_BLOCKS {
            self.blocks.clear();
            self.started_over += 1;
        }
        for index in at / BLOCK..=(at + len - 1) / BLOCK {
            self.blocks.insert(index, block);
        }
    }

    /// The memory `[address, address + bytes)` is uploaded at `now`.
    fn seen(&mut self, address: usize, bytes: usize, now: u32) -> Seen {
        let mut seen = Seen::default();
        let mut youngest: Option<Block> = None;
        if bytes != 0 {
            for index in address / BLOCK..=(address + bytes - 1) / BLOCK {
                seen.blocks += 1;
                if let Some(block) = self.blocks.get(&index) {
                    seen.written += 1;
                    if youngest.is_none_or(|y| block.at_ms > y.at_ms) {
                        youngest = Some(*block);
                    }
                }
            }
        }
        seen.since_last_upload = self
            .uploads
            .get(&address)
            .map(|&before| youngest.is_some_and(|y| y.at_ms > before));
        if self.uploads.len() >= MOST_UPLOADS {
            self.uploads.clear();
        }
        self.uploads.insert(address, now);
        seen.youngest = youngest.map(|y| {
            (
                now.saturating_sub(y.at_ms),
                y.codec,
                y.pages,
                y.s1,
                y.s7,
                self.name(y.name),
            )
        });
        seen
    }
}

fn book() -> std::sync::MutexGuard<'static, Book> {
    static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
    BOOK.get_or_init(|| Mutex::new(Book::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// Counters.
/// DirectStorage requests by codec (0 to 3), and their destination bytes.
static REQ: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static REQ_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Requests to addresses, to physical pages.
static DEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Outputs scored (16 KiB or more), and of them as noisy as random bytes as BC1 or as BC7 blocks, by codec.
static SCORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NOISY_OUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Writes to pages: runs shown at an address, their bytes, writes whose pages no address showed, their bytes.
static SHOWN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Notices sent for what requests wrote (to addresses and to shown runs), their bytes.
static ANNOUNCED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Uploads from title memory by (noisy, a request wrote the memory): 0 plain never written, 1 plain written, 2 noisy never written,
/// 3 noisy written.
static UPLOADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Noisy uploads by the codec of the youngest write.
static NOISY_BY_CODEC: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Uploads of an address seen before: written by a request since the previous upload / not.
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Noisy periods ended (the source cleaned), with a bake during them, big ones, big ones with a bake.
static CLEANED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Bake passes begun, and the ms (since the start) of the last that began and of the last that ended.
static BAKES: AtomicU64 = AtomicU64::new(0);
static BAKE_BEGAN: AtomicU64 = AtomicU64::new(0);
static BAKE_ENDED: AtomicU64 = AtomicU64::new(0);

/// A bake pass begins (`draw.rs early_textures`): the uploads of the textures picked by index run for it.
pub fn bake_began() {
    if on() {
        BAKES.fetch_add(1, Relaxed);
        BAKE_BEGAN.store(crate::host::now_ms().max(1), Relaxed);
    }
}

/// The pass's uploads are done.
pub fn bake_ended() {
    if on() {
        BAKE_ENDED.store(crate::host::now_ms().max(1), Relaxed);
    }
}

fn in_bake() -> bool {
    BAKE_BEGAN.load(Relaxed) > BAKE_ENDED.load(Relaxed)
}

/// A request is about to write `len` bytes (`options` made `codec`; `name` is the title's debug name for it).
pub fn begin(codec: u8, name: &str, pages: bool, len: usize) {
    let c = usize::from(codec & 3);
    REQ[c].fetch_add(1, Relaxed);
    REQ_BYTES[c].fetch_add(len as u64, Relaxed);
    DEST[usize::from(pages)].fetch_add(1, Relaxed);
    let name = book().name_id(name);
    CUR.set(Cur {
        codec,
        pages,
        s1: NONE,
        s7: NONE,
        name,
    });
}

/// The bytes the request produced (called before they are written on): scored for noise as BC1 and as BC7 blocks.
pub fn scored(out: &[u8]) {
    if !on() || out.len() < 16 << 10 {
        return;
    }
    use crate::mosaic::{Family, noise};
    let score = |family| {
        noise(family, out, &[(0, out.len())])
            .filter(|n| n.pairs >= 32)
            .map_or(NONE, |n| (n.score * 100.0).round().clamp(0.0, 100.0) as u8)
    };
    let (s1, s7) = (score(Family::Bc1), score(Family::Bc7));
    let mut cur = CUR.get();
    cur.s1 = s1;
    cur.s7 = s7;
    CUR.set(cur);
    let c = usize::from(cur.codec & 3);
    SCORED[c].fetch_add(1, Relaxed);
    if (s1 != NONE && s1 >= NOISE) || (s7 != NONE && s7 >= NOISE) {
        NOISY_OUT[c].fetch_add(1, Relaxed);
    }
}

fn block_now() -> Block {
    let cur = CUR.get();
    Block {
        at_ms: crate::host::now_ms().min(u64::from(u32::MAX)) as u32,
        codec: cur.codec,
        pages: cur.pages,
        s1: cur.s1,
        s7: cur.s7,
        name: cur.name,
    }
}

/// The request's bytes are in title memory `[at, at + len)` (a destination address) and the title was told.
pub fn wrote_address(at: usize, len: usize) {
    ANNOUNCED[0].fetch_add(1, Relaxed);
    ANNOUNCED[1].fetch_add(len as u64, Relaxed);
    book().write(at, len, block_now());
}

/// The request's bytes are in physical pages, shown now at `runs` (address, bytes); `len` bytes in all. Nothing
/// can be told of a write that no address shows.
pub fn wrote_pages(runs: &[(usize, usize)], len: usize) {
    if runs.is_empty() {
        SHOWN[2].fetch_add(1, Relaxed);
        SHOWN[3].fetch_add(len as u64, Relaxed);
        return;
    }
    let block = block_now();
    let mut book = book();
    for &(at, bytes) in runs {
        SHOWN[0].fetch_add(1, Relaxed);
        SHOWN[1].fetch_add(bytes as u64, Relaxed);
        ANNOUNCED[0].fetch_add(1, Relaxed);
        ANNOUNCED[1].fetch_add(bytes as u64, Relaxed);
        book.write(at, bytes, block);
    }
}

/// What the book says of an upload from title memory `[address, address + bytes)`, and the counters of it. `noisy`:
/// the source was just found as noisy as random bytes (the first time for this address).
pub fn upload(address: usize, bytes: usize, noisy: bool) -> Seen {
    let now = crate::host::now_ms().min(u64::from(u32::MAX)) as u32;
    let mut book = book();
    let seen = book.seen(address, bytes, now);
    if noisy {
        book.open.entry(address).or_insert(Open {
            bakes: BAKES.load(Relaxed),
            big: bytes >= BIG,
        });
    }
    drop(book);
    let written = seen.written != 0;
    UPLOADS[usize::from(noisy) * 2 + usize::from(written)].fetch_add(1, Relaxed);
    if noisy && let Some((_, codec, ..)) = &seen.youngest {
        NOISY_BY_CODEC[usize::from(codec & 3)].fetch_add(1, Relaxed);
    }
    if let Some(since) = seen.since_last_upload {
        AGAIN[usize::from(since)].fetch_add(1, Relaxed);
    }
    seen
}

/// The source at `address` is a picture now: the bakes that ran while it was noisy, if it was followed.
pub fn cleaned(address: usize) -> Option<u64> {
    let open = book().open.remove(&address)?;
    let during = BAKES.load(Relaxed).saturating_sub(open.bakes);
    CLEANED[0].fetch_add(1, Relaxed);
    if during != 0 {
        CLEANED[1].fetch_add(1, Relaxed);
    }
    if open.big {
        CLEANED[2].fetch_add(1, Relaxed);
        if during != 0 {
            CLEANED[3].fetch_add(1, Relaxed);
        }
    }
    Some(during)
}

/// The words a noisy source's log line gets.
pub fn describe(seen: &Seen) -> String {
    let bakes = BAKES.load(Relaxed);
    let bake = format!("bakes_so_far={bakes} in_a_bake_pass={}", in_bake());
    match &seen.youngest {
        None => format!(
            "ds_blocks_written=0/{} (no DirectStorage request ever wrote this memory: the title's own fill, a GPU write landed late or the last occupant's bytes) {bake}",
            seen.blocks
        ),
        Some((age, codec, pages, s1, s7, name)) => {
            let score = |s: u8| {
                if s == NONE {
                    "-".to_string()
                } else {
                    format!("{:.2}", f32::from(s) / 100.0)
                }
            };
            format!(
                "ds_blocks_written={}/{} ds_last_age_ms={age} ds_codec={} ds_to_pages={pages} ds_out_score_bc1={} ds_out_score_bc7={} ds_name={name:?} written_since_last_upload={:?} {bake}",
                seen.written,
                seen.blocks,
                codec_name(*codec),
                score(*s1),
                score(*s7),
                seen.since_last_upload,
            )
        }
    }
}

/// The counters line of the memory line.
pub fn line() -> String {
    let g = |a: &AtomicU64| a.load(Relaxed);
    let by = |a: &[AtomicU64; 4]| {
        format!(
            "raw {} zlib {} bcpack {} both {}",
            g(&a[0]),
            g(&a[1]),
            g(&a[2]),
            g(&a[3])
        )
    };
    let mb = |a: &AtomicU64| g(a) >> 20;
    let (open_now, open_with_bake) = {
        let book = book();
        let bakes = BAKES.load(Relaxed);
        (
            book.open.len(),
            book.open.values().filter(|o| o.bakes < bakes).count(),
        )
    };
    let started_over = book().started_over;
    format!(
        "MOSAIC10 provenance (VICTORY_DS_PROVENANCE): DirectStorage requests by codec: {} ({} / {} / {} / {} MB written), {} to addresses, {} to physical pages; \
         outputs of 16 KiB or more scored {}, as noisy as random bytes (BC1 or BC7 reading) {}; writes to pages: {} runs shown at an address ({} MB), {} writes \
         ({} MB) whose pages no address showed (nothing could be told of those); notices sent for requests' writes {} ({} MB); uploads from title memory: \
         plain {} never written by DirectStorage / {} written, noisy {} / {}, noisy by the youngest write's codec {}; uploads of a known address: {} after a request wrote it since the last, {} without; \
         noisy sources cleaned {} ({} with a bake during, {} big, {} big with a bake), still noisy {} ({} with a bake since); bakes {} (in one now: {}); book started over {}",
        by(&REQ),
        mb(&REQ_BYTES[0]),
        mb(&REQ_BYTES[1]),
        mb(&REQ_BYTES[2]),
        mb(&REQ_BYTES[3]),
        g(&DEST[0]),
        g(&DEST[1]),
        by(&SCORED),
        by(&NOISY_OUT),
        g(&SHOWN[0]),
        mb(&SHOWN[1]),
        g(&SHOWN[2]),
        mb(&SHOWN[3]),
        g(&ANNOUNCED[0]),
        mb(&ANNOUNCED[1]),
        g(&UPLOADS[0]),
        g(&UPLOADS[1]),
        g(&UPLOADS[2]),
        g(&UPLOADS[3]),
        by(&NOISY_BY_CODEC),
        g(&AGAIN[1]),
        g(&AGAIN[0]),
        g(&CLEANED[0]),
        g(&CLEANED[1]),
        g(&CLEANED[2]),
        g(&CLEANED[3]),
        open_now,
        open_with_bake,
        g(&BAKES),
        in_bake(),
        started_over,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(at_ms: u32, codec: u8) -> Block {
        Block {
            at_ms,
            codec,
            pages: true,
            s1: 47,
            s7: NONE,
            name: 0,
        }
    }

    #[test]
    fn a_write_marks_the_blocks_it_touches_and_an_upload_reads_the_youngest() {
        let mut book = Book::default();
        book.write(BLOCK * 10 + 5, BLOCK * 2, block(100, BCPACK | (1 << 2)));
        book.write(BLOCK * 11, 100, block(300, ZLIB));
        // Blocks 10, 11 and 12 are written by the first, 11 again by the second; the texture covers 9 to 12.
        let seen = book.seen(BLOCK * 9, BLOCK * 4, 500);
        assert_eq!((seen.blocks, seen.written), (4, 3));
        let (age, codec, pages, s1, ..) = seen.youngest.clone().unwrap();
        assert_eq!((age, codec, pages, s1), (200, ZLIB, true, 47));
        assert_eq!(seen.since_last_upload, None);
        // The same address again with nothing written between: not written since.
        assert_eq!(
            book.seen(BLOCK * 9, BLOCK * 4, 600).since_last_upload,
            Some(false)
        );
        book.write(BLOCK * 12, 10, block(700, RAW));
        assert_eq!(
            book.seen(BLOCK * 9, BLOCK * 4, 800).since_last_upload,
            Some(true)
        );
    }

    #[test]
    fn memory_no_request_wrote_says_so() {
        let mut book = Book::default();
        let seen = book.seen(BLOCK * 3, BLOCK, 10);
        assert_eq!(
            (seen.blocks, seen.written, seen.youngest.clone()),
            (1, 0, None)
        );
        assert!(describe(&seen).contains("no DirectStorage request ever wrote"));
    }

    #[test]
    fn a_full_book_starts_over_and_names_are_kept_once() {
        let mut book = Book::default();
        assert_eq!(book.name_id(""), 0);
        let a = book.name_id("a");
        assert_eq!(book.name_id("b"), a + 1);
        assert_eq!(book.name_id("a"), a);
        assert_eq!(book.name(a), "a");
        for i in 0..MOST_BLOCKS {
            book.blocks.insert(i, block(1, RAW));
        }
        book.write(0, 1, block(2, RAW));
        assert_eq!((book.blocks.len(), book.started_over), (1, 1));
    }

    #[test]
    fn codec_names_carry_the_bcpack_format() {
        assert_eq!(codec_name(RAW), "raw");
        assert_eq!(codec_name(BOTH | (7 << 2)), "zlib+bcpack(bc7)");
    }
}

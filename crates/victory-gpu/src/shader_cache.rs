//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    key(false)
}

/// [`build`] for the programs the constant-count rule of loops changes (`VICTORY_LOOP_CONST`,
/// `HostShader::loop_const_raised`): the rule and its cap are in this key and not
/// in [`build`]'s, so that turning the rule on or off translates again only those programs.
fn build_per_program() -> [u8; 32] {
    key(true)
}

fn key(per_program: bool) -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if victory_shader::emit::loop_limit_is_named() {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: every translated loop has this limit, whatever its stage"
            );
        }
        if let Some(table) = std::env::var("VICTORY_LOOP_LIMITS")
            .ok()
            .filter(|v| !v.is_empty())
        {
            tracing::warn!(
                table,
                "VICTORY_LOOP_LIMITS: translated loops of these programs and stages stop later"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        // Every switch the translator's code names, by the text of its variable or by the value in
        // force (the ones that are on unless `=0`, the form of the kept skips, the loop limit, the
        // group barriers, the clean-up passes): `emit::translation_fingerprint` lists them from the
        // code itself, so a switch added to the translator is in the key without a line here.
        // (`victory-shader`'s `fingerprint_tests` hold it to that.)
        bytes.extend_from_slice(&victory_shader::emit::translation_fingerprint());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    if per_program {
        hash.update(b"loop-const:");
        hash.update(&victory_shader::emit::loop_const_fingerprint());
    }
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// `VICTORY_DUMP_CONTAINERS=<folder>`: every container the host translates is also written there
/// as `<hash>.cdxil` (the first 16 hex digits of its BLAKE3, the name the runtime gives the title's
/// shaders), once. A recording's `victory replay --retranslate` takes its containers from the
/// `containers` folder beside the captures: point this at it for shaders that are in no title file
/// (the title's upscaler makes its own). Game data: the folder must lie outside any repository.
fn dump_container(container: &[u8]) {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static DONE: std::sync::Mutex<Option<std::collections::HashSet<[u8; 8]>>> = std::sync::Mutex::new(None);
    let Some(dir) = DIR.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("VICTORY_DUMP_CONTAINERS").filter(|v| !v.is_empty())?);
        let inside = dir.ancestors().any(|a| a.join(".git").exists());
        if inside {
            tracing::error!(dir = %dir.display(), "VICTORY_DUMP_CONTAINERS is inside a repository: refused (game data)");
            return None;
        }
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    }) else {
        return;
    };
    let hash = blake3::hash(container);
    let mut key = [0u8; 8];
    key.copy_from_slice(&hash.as_bytes()[..8]);
    let first = DONE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(key);
    if first {
        let path = dir.join(format!("{}.cdxil", &hash.to_hex()[..16]));
        if !path.exists() {
            let _ = std::fs::write(path, container);
        }
    }
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    dump_container(container);
    // (the translation says whether the program has a loop the constant-count rule is about:
    // its entry is kept under the rule's own key when the rule is on, see `cached`)
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => {
            let own = victory_shader::emit::loop_const().then(build_per_program);
            cached(cache, &build(), own.as_ref(), container, translate)
        }
        None => translate(container),
    }
}

/// The id and version of the cache entries' converters ([`Translate`], [`Stored`]): one place, or
/// an entry stored under a key the other never reads.
const ID: &str = "shader.dxil";
const VERSION: u32 = 1;

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        ID
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

/// An entry already made, to be stored at a key of the same converter.
struct Stored(Vec<u8>);

impl Converter for Stored {
    fn id(&self) -> &'static str {
        ID
    }
    fn version(&self) -> u32 {
        VERSION
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        Ok(self.0.clone())
    }
}

/// The entry at `path`, if there is a whole one (a damaged one is removed).
fn read_entry(path: &std::path::Path) -> Option<HostShader> {
    let bytes = std::fs::read(path).ok()?;
    let entry = decode(&bytes);
    if entry.is_none() {
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(path);
    }
    entry
}

/// The translation of `container` under `build`, kept in `cache`. With `per_program` (the key of
/// the constant-count rule of loops, when the rule is on) a program the rule changes is kept
/// under that key and every other under `build`'s alone: the entry says whether the program has
/// such a loop, and an entry under `build`'s that does is not served to a run with the rule on.
/// So a run with the rule on and a run with it off share every program but those.
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    per_program: Option<&[u8; 32]>,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate: &translate,
        ran: AtomicBool::new(false),
    };
    let Some(per_program) = per_program else {
        for _ in 0..2 {
            let path = cache
                .get_or_convert(&converter, &input)
                .map_err(|e| format!("{e:#}"))?;
            if let Some(shader) = read_entry(&path) {
                let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                    (&MISSES, "translated and cached")
                } else {
                    (&HITS, "from the cache")
                };
                counter.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(path = %path.display(), "shader {what}");
                return Ok(shader);
            }
        }
        MISSES.fetch_add(1, Ordering::Relaxed);
        return translate(container);
    };
    let path_of = |input: &[u8]| cache.path_for(&CacheKey::new(&converter, input));
    let shared = path_of(&input);
    if let Some(shader) = read_entry(&shared)
        && !shader.loop_const_raised
    {
        HITS.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(path = %shared.display(), "shader from the cache");
        return Ok(shader);
    }
    // (only a program the rule is about, or one not made yet, gets here)
    let own_input = [&per_program[..], container].concat();
    let own = path_of(&own_input);
    if let Some(shader) = read_entry(&own) {
        HITS.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(path = %own.display(), "shader from the cache (its own key)");
        return Ok(shader);
    }
    let shader = translate(container)?;
    MISSES.fetch_add(1, Ordering::Relaxed);
    // (a failure to store is no failure: the next run translates again)
    let key = if shader.loop_const_raised { &own_input } else { &input };
    if let Err(e) = cache.get_or_convert(&Stored(encode(&shader)), key) {
        tracing::debug!(error = %format!("{e:#}"), "shader not cached");
    }
    Ok(shader)
}

const MAGIC: &[u8; 4] = b"VSH3";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.bindless.len() as u32);
    for &(slot, dword) in &s.bindless {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.sparse.len() as u32);
    out.extend(&s.sparse);
    word(&mut out, u32::from(s.loop_const_raised));
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut bindless = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        bindless.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let sparse = r.list()?;
    let raised = r.word()? != 0;
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        bindless,
        sparse,
        loop_const_raised: raised,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            bindless: vec![(1, 8), (1, 16)],
            sparse: vec![0, 1],
            loop_const_raised: false,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, None, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, None, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], None, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, None, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, None, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, None, b"other", fail).is_err());
    }

    /// The translation of a program as the rule makes it: the program "long" has a loop the rule
    /// is about (it says so whether the rule is on or not), and its code is another one with the
    /// rule on; the others are the same either way.
    fn made(container: &[u8], rule_on: bool) -> HostShader {
        let long = container.starts_with(b"long");
        let mut s = shader();
        s.dxil = match (long, rule_on) {
            (true, true) => b"long, rule on".to_vec(),
            (true, false) => b"long, rule off".to_vec(),
            (false, _) => b"plain".to_vec(),
        };
        s.loop_const_raised = long;
        s
    }

    /// With the constant-count rule on, a program it changes is kept under the rule's key and the
    /// others under the shared key: a run with the rule off finds every program but those, and a
    /// run with the rule on is never served the code made without it, or the other way round.
    #[test]
    fn the_programs_the_rule_changes_are_kept_apart() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let (build, rule) = ([7u8; 32], [9u8; 32]);
        let runs = AtomicU64::new(0);
        let on = std::sync::atomic::AtomicBool::new(true);
        let translate = |c: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(made(c, on.load(Ordering::Relaxed)))
        };
        let count = || runs.load(Ordering::Relaxed);
        let get = |rule_key: Option<&[u8; 32]>, c: &[u8]| {
            on.store(rule_key.is_some(), Ordering::Relaxed);
            cached(&cache, &build, rule_key, c, translate).unwrap()
        };
        // the rule on: both translated, and once each
        for c in [b"long a".as_slice(), b"short".as_slice()] {
            assert_eq!(get(Some(&rule), c), made(c, true));
            assert_eq!(get(Some(&rule), c), made(c, true));
        }
        assert_eq!(count(), 2);
        // the rule off: the other program is found, the one the rule changes is not (and is
        // not served the code made with the rule)
        assert_eq!(get(None, b"short"), made(b"short", false));
        assert_eq!(count(), 2, "shared");
        assert_eq!(get(None, b"long a"), made(b"long a", false));
        assert_eq!(count(), 3, "translated without the rule");
        assert_eq!(get(None, b"long a").dxil, b"long, rule off");
        assert_eq!(count(), 3);
        // the rule on again: neither is translated again, and the long one is found under its
        // key, not served from the entry made without the rule
        assert_eq!(get(Some(&rule), b"long a").dxil, b"long, rule on");
        assert_eq!(get(Some(&rule), b"short"), made(b"short", true));
        assert_eq!(count(), 3);
        // and off again
        assert_eq!(get(None, b"long a").dxil, b"long, rule off");
        assert_eq!(count(), 3);
        // another setting of the rule (its cap, say) is another key for the long one only
        assert_eq!(get(Some(&[10; 32]), b"short"), made(b"short", true));
        assert_eq!(count(), 3);
        assert_eq!(get(Some(&[10; 32]), b"long a").dxil, b"long, rule on");
        assert_eq!(count(), 4);
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        let raised = HostShader { loop_const_raised: true, ..shader() };
        assert_eq!(decode(&encode(&raised)), Some(raised));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// The key is made of the translator's source, the fingerprint of every switch it reads
    /// (`victory-shader`'s `fingerprint_tests` check that each switch is in it), and what the
    /// host tells it (`host_settings`, after the device is made). A list of switches kept here
    /// could fall behind the code: this holds the key to the calls that make it whole.
    #[test]
    fn the_key_is_the_source_the_fingerprint_and_the_host_settings() {
        // (the part of this file that is not its tests)
        let key = include_str!("shader_cache.rs").split("#[cfg(test)]").next().unwrap();
        for part in [
            "env!(\"VICTORY_TRANSLATOR\")",
            "victory_shader::emit::translation_fingerprint()",
            "victory_shader::emit::host_settings()",
            "crate::descriptor::host::probe_view_limit()",
        ] {
            assert!(key.contains(part), "the cache key does not hold {part}");
        }
        // No list of names of switches here again: it is what fell behind before.
        assert!(!key.contains("\"VICTORY_WAVE_"), "a switch is named in the key by hand");
        assert!(!key.contains(".zip("), "two lists are paired in the key");
    }
}

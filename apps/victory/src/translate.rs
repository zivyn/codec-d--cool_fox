//! The offline batch: every shader found goes through the translator, and
//! what it cannot handle yet is tallied (decision 0003).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
#[cfg(windows)]
use victory_shader::emit::host::{self, Host};
use victory_shader::emit::{self, validator::Validator};
use victory_shader::structure::{self, Atom, LaneExit};
use victory_shader::{
    Container, FourCC, HwStage, NativeProgram, RootType, ShaderError, ir, native_programs,
};
use victory_shader::{io, resource};

use crate::shader::{MAX_FILE, Source, sources};

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    translated: usize,
    instructions: usize,
    structured: usize,
    vector: usize,
    guarded: usize,
    /// Guards that read a mask the pass cannot see into.
    opaque: usize,
    lane_branches: usize,
    uniform_branches: usize,
    tracked: usize,
    loaded: usize,
    built: usize,
    constant: usize,
    /// Descriptors and scalar accesses with a computed address term.
    dynamic: usize,
    scalar: usize,
    used: usize,
    /// Used-resource entries whose root parameter no descriptor traces
    /// to, by resource and root type.
    untraced_used: BTreeMap<String, usize>,
    /// Root parameters descriptors trace to that no used entry names.
    unlisted: usize,
    /// Vertex and pixel programs, and those whose I/O was raised.
    io_programs: usize,
    io_raised: usize,
    interpolated: usize,
    vertex_values: usize,
    /// Exports by target kind.
    exports: BTreeMap<&'static str, usize>,
    /// Exports still packed as f16 pairs after the export patch.
    compressed: usize,
    /// Vertex and pixel programs every earlier stage handled, and how far
    /// emission got with them.
    emit_programs: usize,
    emitted: usize,
    validated: usize,
    pipelines: usize,
    /// The same for compute programs.
    cs_programs: usize,
    cs_emitted: usize,
    cs_validated: usize,
    cs_pipelines: usize,
    /// The same for mesh programs.
    ms_programs: usize,
    ms_emitted: usize,
    ms_validated: usize,
    ms_pipelines: usize,
    /// Mesh programs the validator refuses for their output size alone, which the host's
    /// driver takes (`VICTORY_HOST_MESH_OUTPUT_KIB`).
    ms_over_limit: usize,
    /// The same for geometry (and export) programs.
    gs_programs: usize,
    gs_emitted: usize,
    gs_validated: usize,
    gs_pipelines: usize,
    es_programs: usize,
    es_emitted: usize,
    es_validated: usize,
    es_pipelines: usize,
    /// Reason → programs stopped by it, and the first one.
    failed: BTreeMap<String, (usize, String)>,
    /// With `--list`: one line per program and outcome.
    list: bool,
    lines: Vec<String>,
}

impl Tally {
    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn merge(&mut self, other: Tally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.programs += other.programs;
        self.translated += other.translated;
        self.instructions += other.instructions;
        self.structured += other.structured;
        self.vector += other.vector;
        self.guarded += other.guarded;
        self.opaque += other.opaque;
        self.lane_branches += other.lane_branches;
        self.uniform_branches += other.uniform_branches;
        self.tracked += other.tracked;
        self.loaded += other.loaded;
        self.built += other.built;
        self.constant += other.constant;
        self.dynamic += other.dynamic;
        self.scalar += other.scalar;
        self.used += other.used;
        for (k, n) in other.untraced_used {
            *self.untraced_used.entry(k).or_default() += n;
        }
        self.unlisted += other.unlisted;
        self.io_programs += other.io_programs;
        self.io_raised += other.io_raised;
        self.interpolated += other.interpolated;
        self.vertex_values += other.vertex_values;
        self.compressed += other.compressed;
        self.emit_programs += other.emit_programs;
        self.emitted += other.emitted;
        self.validated += other.validated;
        self.pipelines += other.pipelines;
        self.cs_programs += other.cs_programs;
        self.cs_emitted += other.cs_emitted;
        self.cs_validated += other.cs_validated;
        self.cs_pipelines += other.cs_pipelines;
        self.ms_programs += other.ms_programs;
        self.ms_emitted += other.ms_emitted;
        self.ms_validated += other.ms_validated;
        self.ms_pipelines += other.ms_pipelines;
        self.ms_over_limit += other.ms_over_limit;
        self.gs_programs += other.gs_programs;
        self.gs_emitted += other.gs_emitted;
        self.gs_validated += other.gs_validated;
        self.gs_pipelines += other.gs_pipelines;
        self.es_programs += other.es_programs;
        self.es_emitted += other.es_emitted;
        self.es_validated += other.es_validated;
        self.es_pipelines += other.es_pipelines;
        for (k, n) in other.exports {
            *self.exports.entry(k).or_default() += n;
        }
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
    }
}

/// Emitted shaders by label, shared between threads.
type Kept = std::sync::Arc<Mutex<Vec<(String, emit::HostShader)>>>;

/// The optional checks after emission, one set per thread.
struct Checks {
    /// Shaders named in `VICTORY_PAIRS` (`vs+ps,vs+gs+ps,...`, label substrings),
    /// kept to build those pipelines after the walk.
    keep: Option<Kept>,
    validator: Option<Validator>,
    #[cfg(windows)]
    host: Option<(Host, emit::HostShader)>,
}

impl Checks {
    /// Whether host pipelines are made (never without the D3D12 host).
    fn has_host(&self) -> bool {
        #[cfg(windows)]
        return self.host.is_some();
        #[cfg(not(windows))]
        false
    }
}

/// `translate --warm <file>`: the containers whose hash the file names are
/// translated into the run's shader cache, on `jobs` threads; nothing is
/// made on the GPU. A run of the title then finds them there instead of
/// translating each at its first use.
#[cfg(windows)]
pub fn warm(paths: Vec<PathBuf>, file: &Path, jobs: Option<usize>) -> Result<()> {
    // `--warm all`: every container found, whatever its hash.
    let all = file.as_os_str() == "all";
    let mut wanted: HashSet<String> = HashSet::new();
    if !all {
        let text = std::fs::read_to_string(file)?;
        for line in text.lines() {
            for word in line.split(|c: char| !c.is_ascii_hexdigit()) {
                if word.len() == 16 {
                    wanted.insert(word.to_ascii_lowercase());
                }
            }
        }
        anyhow::ensure!(!wanted.is_empty(), "no 16-digit shader hash in {}", file.display());
    }
    // `VICTORY_WARM_SECONDS=<n>`: stop taking new shaders after n seconds
    // (what is done stays in the cache; the next warm-up goes on from there).
    let limit = std::env::var("VICTORY_WARM_SECONDS").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let cfg = victory_core::Config::load()?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let paths = crate::default_paths(paths)?;
    let threads = jobs.unwrap_or(4).max(1);
    let began = std::time::Instant::now();
    let done = Mutex::new(HashSet::new());
    let counts = [const { AtomicUsize::new(0) }; 5];
    for root in &paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else {
                                continue;
                            };
                            let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
                            if limit.is_some_and(|n| began.elapsed().as_secs() >= n) {
                                counts[3].fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            if (!all && !wanted.contains(&hash)) || !lock(&done).insert(hash) {
                                continue;
                            }
                            let n = counts[4].fetch_add(1, Ordering::Relaxed) + 1;
                            if n.is_multiple_of(1000) {
                                println!("warm-up      {n} shaders so far, {:.0} s", began.elapsed().as_secs_f64());
                            }
                            let which = match victory_hle::modules::d3d12x::warm_shader(&bytes) {
                                Ok(true) => 0,
                                Ok(false) => 1,
                                Err(_) => 2,
                            };
                            counts[which].fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
        }
    }
    let [translated, there, failed] = [0, 1, 2].map(|i| counts[i].load(Ordering::Relaxed));
    let asked = if all { "all".to_owned() } else { wanted.len().to_string() };
    let stopped = if counts[3].load(Ordering::Relaxed) > 0 { " (stopped at the time limit)" } else { "" };
    println!(
        "warm-up      {asked} hashes asked, {} found: {translated} translated now, {there} in the cache already, {failed} do not translate; {:.1} s on {threads} threads{stopped}",
        translated + there + failed,
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run(
    paths: Vec<PathBuf>,
    validate: bool,
    pipelines: bool,
    list: bool,
    jobs: Option<usize>,
) -> Result<()> {
    #[cfg(not(windows))]
    anyhow::ensure!(!pipelines, "--pipelines needs the D3D12 host (Windows)");
    // Dumped shaders and validator reports are game-derived (rule #1).
    if let Some(dir) = std::env::var_os("VICTORY_EMIT_DUMP") {
        victory_core::ensure_outside_repo(Path::new(&dir))?;
    }
    let paths = crate::default_paths(paths)?;
    // `VICTORY_HOST_MAX_WAVE=32`: translate as for a host whose waves have
    // at most 32 lanes (as the runtime does on such a card).
    if let Some(n) = std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_host_max_wave(n);
    }
    // `VICTORY_HOST_LDS_KIB=48`: as for a card that runs more shared memory than D3D12's 32 KiB
    // (NVIDIA's, which the runtime says so for).
    if let Some(n) = std::env::var("VICTORY_HOST_LDS_KIB").ok().and_then(|v| v.parse::<u32>().ok()) {
        victory_shader::emit::set_host_lds_bytes(n * 1024);
    }
    // `VICTORY_HOST_MESH_OUTPUT_KIB=64`: as for a card whose mesh shaders may have more output than
    // the 32 KiB the DXIL validator allows (NVIDIA's, which the runtime says so for).
    if let Some(n) = std::env::var("VICTORY_HOST_MESH_OUTPUT_KIB").ok().and_then(|v| v.parse::<u32>().ok()) {
        victory_shader::emit::set_host_mesh_output_bytes(n * 1024);
    }
    // `VICTORY_HOST_RDNA=1`: as for an AMD RDNA card (`VICTORY_RDNA_FLOAT`).
    victory_shader::emit::set_host_rdna(std::env::var_os("VICTORY_HOST_RDNA").is_some_and(|v| v == "1"));
    let dll = validate.then(Validator::default_path).flatten();
    if validate {
        Validator::load(dll.as_deref()).map_err(anyhow::Error::msg)?;
        println!(
            "validator    {}",
            dll.as_ref()
                .map_or("dxil.dll".into(), |p| p.display().to_string())
        );
    }
    #[cfg(windows)]
    if pipelines {
        Host::new(false).map_err(anyhow::Error::msg)?;
    }
    // `vs+ps`, or `vs+gs+ps` for a geometry shader between them.
    let pairs: Vec<Vec<String>> = std::env::var("VICTORY_PAIRS")
        .unwrap_or_default()
        .split(',')
        .map(|p| p.split('+').map(|n| n.trim().to_owned()).collect::<Vec<_>>())
        .filter(|p| matches!(p.len(), 2 | 3))
        .collect();
    let kept = std::sync::Arc::new(Mutex::new(Vec::new()));
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let seen = Mutex::new(HashSet::new());
    let total = Mutex::new(Tally::default());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        let mut t = Tally {
                            list,
                            ..Tally::default()
                        };
                        let mut checks = Checks {
                            keep: (!pairs.is_empty()).then(|| kept.clone()),
                            validator: validate
                                .then(|| Validator::load(dll.as_deref()).ok())
                                .flatten(),
                            #[cfg(windows)]
                            host: pipelines
                                .then(|| Host::new(false).ok().map(|h| (h, host::stub_ps())))
                                .flatten(),
                        };
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            translate(job, entry.path(), &seen, &mut t, &mut checks);
                        }
                        lock(&total).merge(t);
                    });
                }
            });
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    println!(
        "programs     {} translated of {} ({} IR instructions)",
        t.translated, t.programs, t.instructions
    );
    println!(
        "structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; \
         branches {} per lane, {} uniform)",
        t.structured,
        t.translated,
        t.vector,
        t.guarded,
        t.opaque,
        t.lane_branches,
        t.uniform_branches
    );
    println!(
        "resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; \
         {} scalar accesses; {} with a computed term)",
        t.tracked, t.translated, t.loaded, t.built, t.constant, t.scalar, t.dynamic
    );
    println!(
        "  used-resource entries {}: {} not traced {:?}; {} traced parameters not listed",
        t.used,
        t.untraced_used.values().sum::<usize>(),
        t.untraced_used,
        t.unlisted
    );
    println!(
        "I/O          {} of {} vertex and pixel programs raised ({} interpolations, \
         {} vertex values; exports {:?}, {} still f16 pairs)",
        t.io_raised, t.io_programs, t.interpolated, t.vertex_values, t.exports, t.compressed
    );
    println!(
        "DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines",
        t.emitted, t.emit_programs, t.validated, t.pipelines
    );
    println!(
        "             {} emitted of {} compute programs; {} validated, {} pipelines",
        t.cs_emitted, t.cs_programs, t.cs_validated, t.cs_pipelines
    );
    println!(
        "             {} emitted of {} mesh programs; {} validated, {} pipelines",
        t.ms_emitted, t.ms_programs, t.ms_validated, t.ms_pipelines
    );
    if t.ms_over_limit > 0 {
        println!(
            "             {} more mesh programs validate but for an output past 32 KiB, which the host takes ({} KiB)",
            t.ms_over_limit,
            emit::host_mesh_output_bytes() / 1024
        );
    }
    if t.gs_programs > 0 {
        println!(
            "             {} emitted of {} geometry programs; {} validated, {} pipelines",
            t.gs_emitted, t.gs_programs, t.gs_validated, t.gs_pipelines
        );
    }
    if t.es_programs > 0 {
        println!(
            "             {} emitted of {} export (Es) programs; {} validated, {} pipelines",
            t.es_emitted, t.es_programs, t.es_validated, t.es_pipelines
        );
    }
    #[cfg(not(windows))]
    anyhow::ensure!(pairs.is_empty(), "VICTORY_PAIRS needs the D3D12 host (Windows)");
    #[cfg(windows)]
    if !pairs.is_empty() {
        let host = Host::new(false).map_err(anyhow::Error::msg)?;
        let kept = lock(&kept);
        // The first emitted program with the name; a vertex shader is the
        // plain one of its container before its export program.
        let find = |name: &str| {
            let found: Vec<_> = kept.iter().filter(|(l, _)| l.contains(name)).collect();
            found
                .iter()
                .find(|(_, s)| s.stage == HwStage::Vs)
                .or(found.first())
                .copied()
        };
        for names in &pairs {
            let shaders: Vec<_> = names.iter().map(|n| find(n)).collect();
            let made = match shaders[..] {
                [Some((_, vs)), Some((_, ps))] => if vs.stage == HwStage::Ms {
                    host.mesh_pipeline(vs, ps)
                } else {
                    host.pipeline(vs, ps)
                }
                .map(|_| "pipeline created".to_owned())
                .unwrap_or_else(|e| e),
                [Some((_, vs)), Some((_, gs)), Some((_, ps))] => host
                    .geometry_pipeline(vs, gs, ps)
                    .map(|_| "pipeline created".to_owned())
                    .unwrap_or_else(|e| e),
                _ => "not emitted".to_owned(),
            };
            println!("pair {}: {made}", names.join(" + "));
        }
    }
    if footprint_stats() {
        foot_print();
    }
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:>7}  {reason}  (e.g. {example})");
    }
    Ok(())
}

/// Every shader found into the cache runs translate from.
#[cfg(windows)]
pub fn precompile(paths: Vec<PathBuf>, jobs: Option<usize>) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let paths = crate::default_paths(paths)?;
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let started = std::time::Instant::now();
    let seen = Mutex::new(HashSet::new());
    let done = AtomicUsize::new(0);
    let failed = Mutex::new(BTreeMap::<String, (usize, String)>::new());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else { continue };
                            let hash = blake3::hash(&bytes);
                            if !lock(&seen).insert(hash) {
                                continue;
                            }
                            match victory_hle::modules::d3d12x::precompile(&bytes) {
                                Ok(_) => {
                                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                                    if n.is_multiple_of(1000) {
                                        println!("{n} shaders in the cache, {:.0} s", started.elapsed().as_secs_f64());
                                    }
                                }
                                Err(why) => {
                                    let mut failed = lock(&failed);
                                    failed.entry(why).or_insert_with(|| (0, hash.to_hex()[..16].to_owned())).0 += 1;
                                }
                            }
                        }
                    });
                }
            });
        }
    }
    let failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "{} shaders in the cache, {} do not translate, {:.0} s",
        done.load(Ordering::Relaxed),
        failed.values().map(|f| f.0).sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    for (why, (n, hash)) in failed {
        println!("  {n:>5}  {why}  (e.g. {hash})");
    }
    Ok(())
}

fn translate(
    source: &Source,
    path: &Path,
    seen: &Mutex<HashSet<blake3::Hash>>,
    t: &mut Tally,
    checks: &mut Checks,
) {
    let example = || format!("{}{}", path.display(), source.label());
    let Some(bytes) = source.bytes() else {
        return t.fail("corrupt record".into(), example);
    };
    // The hash a run's log names the shader by (`hash=` in "first bind",
    // "shader does not translate", "host pipeline refused").
    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
    // (`VICTORY_LOOP_WHY=1` names a program by the start of this hash)
    if emit::loop_why() || emit::hang_audit() {
        emit::set_program_tag(&bytes);
    }
    // Diagnostics: `VICTORY_TRANSLATE_ONLY=<hash prefix>,...` translates
    // those containers alone.
    static ONLY: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("VICTORY_TRANSLATE_ONLY")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    if !only.is_empty() && !only.iter().any(|o| hash.starts_with(o.as_str())) {
        return;
    }
    let example = || format!("{}{} #{hash}", path.display(), source.label());
    t.containers += 1;
    let Ok(container) = Container::parse(&bytes) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    let Some(dxil) = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC)).map(|p| p.data) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    // `~`: the hash of the code alone; containers that differ only around
    // it are translated once, the others listed as duplicates of it.
    let code = blake3::hash(dxil);
    let code8 = code.to_hex()[..8].to_owned();
    let example = || format!("{} ~{code8}", example());
    // `VICTORY_DUMP_MATCH=<dir>;<text>|<text>...`: the containers whose
    // line holds one of the texts (a name, `#hash`), as the title has them.
    if let Ok(spec) = std::env::var("VICTORY_DUMP_MATCH")
        && let Some((dir, texts)) = spec.split_once(';')
    {
        let line = example();
        if texts.split('|').any(|text| !text.is_empty() && line.contains(text)) {
            let name: String = source
                .label()
                .chars()
                .skip_while(|c| *c != ' ')
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                .take(70)
                .collect();
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(std::path::Path::new(dir).join(format!("{name}.{hash}.cdxil")), &bytes[..]);
        }
    }
    if !lock(seen).insert(code) {
        t.duplicates += 1;
        if t.list {
            t.lines.push(format!("{}  duplicate", example()));
        }
        return;
    }
    let programs = match native_programs(dxil) {
        Ok(p) => p,
        Err(e) => return t.fail(e.to_string(), example),
    };
    // `VICTORY_FAIL_DUMP=<dir>`: the first 3 containers of each failure reason, as the title
    // has them (`.cdxil`), to work on a translator gap offline
    let dump = std::env::var_os("VICTORY_FAIL_DUMP");
    let before: Option<BTreeMap<String, usize>> = dump.as_ref().map(|_| t.failed.iter().map(|(k, v)| (k.clone(), v.0)).collect());
    translate_programs(&container, programs, &example, t, checks);
    if let (Some(dir), Some(before)) = (dump, before) {
        for (reason, (n, _)) in &t.failed {
            let was = before.get(reason).copied().unwrap_or(0);
            if *n > was && was < 3 {
                let stem: String = reason.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).take(60).collect();
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}_{was}.cdxil")), &bytes[..]);
            }
        }
    }
}

fn translate_programs(container: &Container, programs: Vec<NativeProgram>, example: &dyn Fn() -> String, t: &mut Tally, checks: &mut Checks) {
    for p in programs {
        t.programs += 1;
        if footprint_stats() {
            foot_tally(&p);
        }
        match victory_shader::spill::build(&p) {
            Ok(program) => {
                t.translated += 1;
                t.instructions += program.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
                // Per-lane descriptors are traced on the per-lane form; its
                // failure is listed after the resources' and I/O's.
                let structured = structure::structure(&program);
                let lanes = structured.as_ref().ok();
                let res = match resource::track(&program, &p.layout, p.stage, lanes) {
                    Ok(r) => {
                        tally_resources(&p, &r, t);
                        Some(r)
                    }
                    Err(ShaderError::Unsupported { offset, what }) => {
                        t.fail(format!("resources: {what}"), || {
                            format!("{} {:?} at {offset:#x}", example(), p.stage)
                        });
                        None
                    }
                    Err(e) => {
                        t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage));
                        None
                    }
                };
                let graphics = matches!(p.stage, HwStage::Vs | HwStage::Ps);
                let compute = p.stage == HwStage::Cs;
                let mut raised = None;
                if graphics || compute || matches!(p.stage, HwStage::Ms | HwStage::Gs | HwStage::Es)
                {
                    t.io_programs += usize::from(graphics);
                    match io::raise(&program, &p) {
                        Ok(r) => {
                            if graphics {
                                tally_io(&r, t);
                            }
                            raised = Some(r);
                        }
                        Err(ShaderError::Unsupported { offset, what }) => t
                            .fail(format!("I/O: {what}"), || {
                                format!("{} {:?} at {offset:#x}", example(), p.stage)
                            }),
                        Err(e) => t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage)),
                    }
                }
                let structured = match structured {
                    Ok(s) => {
                        tally_structured(&program, &s, t);
                        Some(s)
                    }
                    Err(e) => {
                        let reason = match e {
                            ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                            ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                            e => e.to_string(),
                        };
                        t.fail(reason, || format!("{} {:?}", example(), p.stage));
                        None
                    }
                };
                if let (Some(r), Some(i), Some(s)) = (res, raised, structured) {
                    let label = || format!("{} {:?}", example(), p.stage);
                    *counter(t, p.stage, 0) += 1;
                    match emit::emit(container, &p, &program, &s, &i, &r) {
                        Ok(shader) => {
                            census_line(&label(), &p, &program, &shader, &r, &s);
                            *counter(t, p.stage, 1) += 1;
                            check(shader, t, checks, label);
                        }
                        Err(ShaderError::Unsupported { offset, what }) => t
                            .fail(format!("emit: {what}"), || {
                                format!("{} at {offset:#x}", label())
                            }),
                        Err(e) => t.fail(format!("emit: {e}"), label),
                    }
                }
            }
            Err(e) => {
                let reason = match e {
                    ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                    e => e.to_string(),
                };
                t.fail(reason, || format!("{} {:?}", example(), p.stage));
            }
        }
    }
}

/// `VICTORY_SHADER_CENSUS=<file>`: one line per emitted program, appended:
/// its label, the console program's instructions by encoding class (a
/// static count of the whole program, not of one thread's path), the
/// host module's instructions by kind (`emit::census::KINDS`), and the
/// program's shape (`shape_columns`, the `x_` columns). With `-` as the file
/// the lines go to stderr behind a `CENSUS` tab (a run whose stderr comes back
/// but whose files do not: the corpus box).
fn census_line(
    label: &str,
    native: &NativeProgram,
    p: &ir::Program,
    shader: &emit::HostShader,
    res: &resource::Resources,
    st: &structure::Structured,
) {
    use std::io::Write;
    use victory_shader::gfx10::Fields;
    static OUT: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    static STDERR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let to_stderr = *STDERR.get_or_init(|| std::env::var_os("VICTORY_SHADER_CENSUS").is_some_and(|v| v == "-"));
    let out = if to_stderr {
        None
    } else {
        let Some(out) = OUT.get_or_init(|| {
            let path = std::env::var_os("VICTORY_SHADER_CENSUS")?;
            let file = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
            Some(Mutex::new(file))
        }) else {
            return;
        };
        Some(out)
    };
    let Some(census) = emit::census::take(&shader.dxil) else {
        return;
    };
    // total, vector, scalar, descriptor loads, buffer and memory, image, LDS, control, other
    let mut console = [0u32; 9];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        console[0] += 1;
        let k = match &inst.fields {
            Fields::Valu(_) => 1,
            Fields::Sop { .. } => 2,
            Fields::Smem { .. } => 3,
            Fields::Buffer { .. } | Fields::Flat { .. } => 4,
            Fields::Image { .. } => 5,
            Fields::Ds { .. } => 6,
            Fields::Sopp { .. } => 7,
            _ => 8,
        };
        console[k] += 1;
    }
    let mut line = format!("{label}\twave64={}", u8::from(native.wave64));
    for (name, n) in ["c_total", "c_valu", "c_sop", "c_smem", "c_buffer", "c_image", "c_ds", "c_sopp", "c_other"].iter().zip(console) {
        line.push_str(&format!("\t{name}={n}"));
    }
    for (name, n) in emit::census::KINDS.iter().zip(census.counts) {
        line.push_str(&format!("\t{name}={n}"));
    }
    for (name, n) in shape_columns(native, p, shader, res, st) {
        line.push_str(&format!("\t{name}={n}"));
    }
    line.push('\n');
    match out {
        Some(out) => {
            let _ = lock(out).write_all(line.as_bytes());
        }
        None => {
            // One write, so the lines of two threads do not mix.
            let _ = std::io::stderr().lock().write_all(format!("CENSUS\t{line}").as_bytes());
        }
    }
}

/// The `x_` columns of a census line: what the console program does that the
/// host pays for in a particular way (a column's name says which cost it
/// points at). Counts of the whole program, not of one thread's path. None of
/// it reads the emitted module, so none of it is in the shader cache's key.
fn shape_columns(
    native: &NativeProgram,
    p: &ir::Program,
    shader: &emit::HostShader,
    res: &resource::Resources,
    st: &structure::Structured,
) -> Vec<(&'static str, u32)> {
    use victory_shader::ResourceType;
    use victory_shader::gfx10::{Fields, Operand};
    // Every column is always written, so the file is a table.
    const NAMES: [&str; 32] = [
        "x_readfirstlane", // v_readfirstlane_b32: a waterfall's read (or a uniform's)
        "x_readlane",      // v_readlane_b32, v_writelane_b32: a lane picked by number
        "x_dpp",           // a vector ALU with a DPP modifier: a lane exchange
        "x_permlane",      // v_permlane*, ds_swizzle, ds_(b)permute
        "x_mbcnt",         // v_mbcnt_*: the lane's index among the active ones
        "x_f64",           // 64-bit float or integer vector ALU
        "x_pk16",          // packed 16-bit and mixed-precision vector ALU
        "x_f16",           // other 16-bit vector ALU
        "x_legacy",        // v_*_legacy_f32: the 0 * anything = 0 products
        "x_trans",         // quarter rate: rcp, rsq, sqrt, sin, cos, exp, log
        "x_div",           // v_div_scale, v_div_fmas, v_div_fixup: a division
        "x_cndmask",       // v_cndmask_b32
        "x_vcmp",          // v_cmp*: a lane mask
        "x_sbuf_insts",    // s_buffer_load_dword*: instructions
        "x_sbuf_dwords",   // ... and the dwords they read
        "x_sload",         // s_load_dword*: descriptors and pointers
        "x_img_sample",    // image_sample*
        "x_img_gather",    // image_gather4*
        "x_img_load",      // image_load*, image_get_resinfo
        "x_img_store",     // image_store*
        "x_img_atomic",    // image_atomic*
        "x_bvh",           // image_bvh*_intersect_ray
        "x_buf_load",      // buffer_load*, tbuffer_load*
        "x_buf_store",     // buffer_store*, tbuffer_store*
        "x_buf_atomic",    // buffer_atomic*
        "x_ds_atomic",     // ds_ atomics
        "x_saveexec",      // s_*_saveexec_*: an EXEC mask taken and restored
        "x_execbr",        // s_cbranch_execz / execnz
        "x_backward",      // branches backward: loops
        "x_branch",        // every other branch
        "x_barrier",       // s_barrier
        "x_gds",           // GDS ds_ ops
    ];
    let mut c = [0u32; 32];
    macro_rules! hit {
        ($i:expr) => {
            c[$i] += 1
        };
    }
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        match &inst.fields {
            Fields::Valu(v) => {
                if v.dpp.is_some() {
                    hit!(2);
                }
                match name {
                    "v_readfirstlane_b32" => hit!(0),
                    "v_readlane_b32" | "v_writelane_b32" => hit!(1),
                    "v_cndmask_b32" => hit!(11),
                    n if n.starts_with("v_permlane") => hit!(3),
                    n if n.starts_with("v_mbcnt") => hit!(4),
                    n if n.starts_with("v_pk_") || n.contains("_mix") => hit!(6),
                    n if n.contains("legacy") => hit!(8),
                    n if n.starts_with("v_cmp") => hit!(12),
                    n if n.starts_with("v_div_") => hit!(10),
                    n if ["v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_", "v_exp_", "v_log_"]
                        .iter()
                        .any(|t| n.starts_with(t)) =>
                    {
                        hit!(9)
                    }
                    _ => {}
                }
                if name.contains("_f64") || name.contains("_u64") || name.contains("_i64") {
                    hit!(5);
                } else if name.contains("_f16") && !name.starts_with("v_pk_") {
                    hit!(7);
                }
            }
            Fields::Smem { .. } => {
                if let Some(rest) = name.strip_prefix("s_buffer_load_dword") {
                    hit!(13);
                    c[14] += match rest {
                        "x2" => 2,
                        "x4" => 4,
                        "x8" => 8,
                        "x16" => 16,
                        _ => 1,
                    };
                } else if name.starts_with("s_load") {
                    hit!(15);
                }
            }
            Fields::Image { .. } => match name {
                n if n.starts_with("image_sample") => hit!(16),
                n if n.starts_with("image_gather") => hit!(17),
                n if n.starts_with("image_load") || n.starts_with("image_get_resinfo") => hit!(18),
                n if n.starts_with("image_store") => hit!(19),
                n if n.starts_with("image_atomic") => hit!(20),
                n if n.starts_with("image_bvh") => hit!(21),
                _ => {}
            },
            Fields::Buffer { .. } => match name {
                n if n.contains("atomic") => hit!(24),
                n if n.contains("load") => hit!(22),
                n if n.contains("store") => hit!(23),
                _ => {}
            },
            Fields::Ds { gds, .. } => {
                if name.contains("swizzle") || name.contains("permute") {
                    hit!(3);
                }
                let atomic_token = ["_add_", "_sub_", "_inc_", "_dec_", "_and_", "_or_", "_xor_", "_min_", "_max_", "_cmpst_", "_wrxchg", "_mskor"]
                    .iter()
                    .any(|t| name.contains(t));
                if atomic_token && !name.starts_with("ds_write") && !name.starts_with("ds_read") {
                    hit!(25);
                }
                if *gds {
                    hit!(31);
                }
            }
            Fields::Sop { .. } if name.contains("saveexec") => hit!(26),
            Fields::Sopp { imm } => {
                if name.starts_with("s_cbranch_exec") {
                    hit!(27);
                } else if name.starts_with("s_cbranch") || name == "s_branch" {
                    if (*imm as i16) < 0 {
                        hit!(28);
                    } else {
                        hit!(29);
                    }
                } else if name == "s_barrier" {
                    hit!(30);
                }
            }
            _ => {}
        }
    }
    // Waterfall-shaped loops: a block that branches back to itself on EXEC and reads the first
    // lane, and how many of them the tracker proved (`x_wf_blocks`): the rest run as loops.
    let (mut shaped, mut sendmsg, mut movrel, mut movrel_span) = (0u32, 0u32, 0u32, 0u32);
    for (b, block) in p.blocks.iter().enumerate() {
        let looped = matches!(block.exit, ir::Exit::Branch { taken, not_taken } if taken == b && not_taken != b)
            && block.insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz");
        if looped && block.insts.iter().any(|i| i.name() == "v_readfirstlane_b32") {
            shaped += 1;
        }
        sendmsg += block.insts.iter().filter(|i| i.name().starts_with("s_sendmsg")).count() as u32;
        // `v_movrel*`: a register indexed by M0, which the host reads or writes as a chain of
        // compares and selects over every register from the encoded one to the program's last.
        for inst in &block.insts {
            if let Fields::Valu(v) = &inst.fields
                && inst.name().starts_with("v_movrel")
            {
                movrel += 1;
                let reg = match (v.src.first(), v.dst) {
                    (Some(&Operand::Vector { reg, .. }), _) if inst.name() != "v_movreld_b32" => reg,
                    (_, Some(Operand::Vector { reg, .. })) => reg,
                    _ => 0,
                };
                movrel_span += u32::from(native.vgprs).saturating_sub(u32::from(reg));
            }
        }
    }
    let mut proven_blocks: Vec<usize> = res.waterfall.compares.iter().map(|s| s.0).collect();
    proven_blocks.sort_unstable();
    proven_blocks.dedup();
    let mut out: Vec<(&'static str, u32)> = NAMES.iter().copied().zip(c).collect();
    out.push(("x_wf_loops", shaped));
    out.push(("x_wf_blocks", proven_blocks.len() as u32));
    out.push(("x_sendmsg", sendmsg));
    out.push(("x_movrel", movrel));
    out.push(("x_movrel_span", movrel_span));
    // The group: its lanes, the declared mesh maxima, the LDS the program asks for (a compute
    // program's `COMPUTE_PGM_RSRC2.LDS_SIZE`, 512-byte units; a mesh program's bytes).
    let (threads, max_v, max_p, lds) = match &native.io {
        victory_shader::native::StageIo::Cs(cs) => {
            (cs.threads[0] * cs.threads[1] * cs.threads[2], 0, 0, (cs.rsrc2 >> 15 & 0x1FF) * 512)
        }
        victory_shader::native::StageIo::Ms(ms) => (ms.threads, ms.max_vertices, ms.max_primitives, ms.lds_bytes),
        _ => (0, 0, 0, 0),
    };
    out.extend([("x_threads", threads), ("x_mesh_maxv", max_v), ("x_mesh_maxp", max_p), ("x_lds_bytes", lds)]);
    let kinds = |k: ResourceType| native.used.iter().filter(|u| u.kind == k).count() as u32;
    let guarded = st.guards.iter().flatten().filter(|g| g.is_some()).count() as u32;
    let (mut lane, mut uniform) = (0u32, 0u32);
    for exit in &st.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
                uniform += 1;
            } else {
                lane += 1;
            }
        }
    }
    out.extend([
        ("x_vgprs", u32::from(native.vgprs)),
        ("x_blocks_isa", p.blocks.len() as u32),
        ("x_used_srv", kinds(ResourceType::Srv)),
        ("x_used_uav", kinds(ResourceType::Uav)),
        ("x_used_cbv", kinds(ResourceType::Cbv)),
        ("x_used_smp", kinds(ResourceType::Sampler)),
        ("x_root_cbv", shader.root_cbvs.len() as u32),
        ("x_root_srv", shader.root_srvs.len() as u32),
        ("x_root_uav", shader.root_uavs.len() as u32),
        ("x_imm_samplers", shader.samplers.len() as u32),
        ("x_descriptors", res.descriptors.len() as u32),
        ("x_lane_copied", res.lane_copied.len() as u32),
        ("x_wf_reads", res.waterfall.reads.len() as u32),
        ("x_wf_compares", res.waterfall.compares.len() as u32),
        ("x_wf_loads", res.waterfall.loads.len() as u32),
        ("x_guarded", guarded),
        ("x_lane_branches", lane),
        ("x_uniform_branches", uniform),
    ]);
    out
}

/// Validates an emitted shader if asked to.
fn check(
    mut shader: emit::HostShader,
    t: &mut Tally,
    checks: &mut Checks,
    label: impl Fn() -> String,
) {
    if let Some(keep) = &checks.keep {
        lock(keep).push((label(), shader.clone()));
    }
    // `VICTORY_BINDLESS_CENSUS=<file>`: the programs that have table entries only windows read
    // (`VICTORY_BINDLESS_BUFFERS`), a line each, and how many entries.
    if !shader.bindless.is_empty()
        && let Ok(path) = std::env::var("VICTORY_BINDLESS_CENSUS")
        && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path)
    {
        use std::io::Write as _;
        let _ = writeln!(file, "{}  {}", label(), shader.bindless.len());
    }
    // With `--list`: a hash of the module and of what the host binds for it,
    // to show which shaders a change to the translator touches.
    if t.list {
        let hash = blake3::hash(format!("{shader:?}").as_bytes()).to_hex();
        t.lines.push(format!("{}  emitted {}", label(), &hash[..16]));
    }
    // `VICTORY_EMIT_DUMP` with `--list`: every emitted shader as a file.
    if t.list
        && let Ok(dir) = std::env::var("VICTORY_EMIT_DUMP")
    {
        let name: String = label()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let _ = std::fs::write(
            format!("{dir}/{}.dxil", &name[name.len().saturating_sub(100)..]),
            &shader.dxil,
        );
    }
    #[cfg(windows)]
    if let Some((h, stub_ps)) = &checks.host {
        let made = match shader.stage {
            HwStage::Vs | HwStage::Es => h.pipeline(&shader, stub_ps).map(drop),
            HwStage::Cs => h.compute_pipeline(&shader).map(drop),
            HwStage::Ms => h.mesh_pipeline(&shader, stub_ps).map(drop),
            HwStage::Gs => host::stub_vs(&shader)
                .and_then(|vs| h.geometry_pipeline(&vs, &shader, stub_ps).map(drop)),
            _ => host::stub_vs(&shader).and_then(|vs| h.pipeline(&vs, &shader).map(drop)),
        };
        match made {
            Ok(()) => {
                *counter(t, shader.stage, 3) += 1;
                if t.list {
                    t.lines.push(format!("{}  pipeline created", label()));
                }
            }
            Err(e) => t.fail(format!("pipeline: {e}"), &label),
        }
    }
    let Some(v) = checks.validator.as_mut() else {
        if t.list && !checks.has_host() {
            t.lines.push(format!("{}  emitted", label()));
        }
        return;
    };
    match v.validate(&mut shader.dxil) {
        Ok(()) => {
            *counter(t, shader.stage, 2) += 1;
            if t.list {
                t.lines.push(format!("{}  validated", label()));
            }
        }
        Err(text) => {
            let first = text
                .lines()
                .find(|l| l.contains("error"))
                .unwrap_or(text.lines().next().unwrap_or(""))
                .to_owned();
            if let Ok(dir) = std::env::var("VICTORY_EMIT_DUMP") {
                let n = t
                    .failed
                    .get(&format!("validator: {first}"))
                    .map_or(0, |f| f.0);
                if n < 3 {
                    let name = format!(
                        "{dir}/{}_{n}",
                        first
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .take(40)
                            .collect::<String>()
                    );
                    let _ = std::fs::write(format!("{name}.dxil"), &shader.dxil);
                    let _ = std::fs::write(format!("{name}.txt"), format!("{}\n{text}", label()));
                }
            }
            // (the translator emits a mesh program past the validator's 32 KiB of output only
            // within the host's limit)
            if shader.stage == HwStage::Ms
                && first.contains("output size is greater than 32768")
                && emit::host_mesh_output_bytes() > 32 * 1024
            {
                t.ms_over_limit += 1;
                if t.list {
                    t.lines.push(format!(
                        "{}  validated except its output size (the host takes {} KiB)",
                        label(),
                        emit::host_mesh_output_bytes() / 1024
                    ));
                }
                return;
            }
            t.fail(format!("validator: {first}"), label);
        }
    }
}

/// Emission counts of `stage`'s kind: 0 programs, 1 emitted, 2 validated,
/// 3 pipelines.
fn counter(t: &mut Tally, stage: HwStage, k: usize) -> &mut usize {
    let [a, b, c, d] = match stage {
        HwStage::Cs => [
            &mut t.cs_programs,
            &mut t.cs_emitted,
            &mut t.cs_validated,
            &mut t.cs_pipelines,
        ],
        HwStage::Ms => [
            &mut t.ms_programs,
            &mut t.ms_emitted,
            &mut t.ms_validated,
            &mut t.ms_pipelines,
        ],
        HwStage::Gs => [
            &mut t.gs_programs,
            &mut t.gs_emitted,
            &mut t.gs_validated,
            &mut t.gs_pipelines,
        ],
        HwStage::Es => [
            &mut t.es_programs,
            &mut t.es_emitted,
            &mut t.es_validated,
            &mut t.es_pipelines,
        ],
        _ => [
            &mut t.emit_programs,
            &mut t.emitted,
            &mut t.validated,
            &mut t.pipelines,
        ],
    };
    [a, b, c, d].into_iter().nth(k).expect("0 to 3")
}

fn tally_io(r: &io::Io, t: &mut Tally) {
    t.io_raised += 1;
    for (_, i) in &r.interps {
        match i {
            io::Interp::Interpolated { .. } => t.interpolated += 1,
            io::Interp::Vertex { .. } => t.vertex_values += 1,
            io::Interp::Weighted { .. } => t.interpolated += 1,
        }
    }
    for e in &r.exports {
        let kind = match e.target {
            io::Target::Color(_) => "color",
            io::Target::Depth => "depth",
            io::Target::Null => "null",
            io::Target::Position(_) => "position",
            io::Target::Param { .. } => "param",
            io::Target::Unread => "unread param",
            io::Target::Primitive => "primitive",
            io::Target::PrimitiveParam { .. } => "primitive param",
        };
        *t.exports.entry(kind).or_default() += 1;
        t.compressed += usize::from(e.compressed);
    }
}

fn tally_resources(p: &NativeProgram, r: &resource::Resources, t: &mut Tally) {
    t.tracked += 1;
    t.scalar += r.scalar.len();
    t.dynamic += r.scalar.iter().filter(|s| s.1.dynamic.is_some()).count();
    let address = |load| r.scalar.iter().find(|s| s.0 == load).map(|s| s.1);
    let mut traced = HashSet::new();
    for leaf in r.descriptors.iter().flat_map(|d| d.source.leaves()) {
        let a = match *leaf {
            resource::Source::Loaded { load, .. } | resource::Source::Fetched { load, .. } => {
                t.loaded += 1;
                address(load)
            }
            resource::Source::Built { address, .. } => {
                t.built += 1;
                t.dynamic += usize::from(address.dynamic.is_some());
                Some(address)
            }
            resource::Source::Constant(_) => {
                t.constant += 1;
                None
            }
            resource::Source::Phi { .. }
            | resource::Source::Select { .. }
            | resource::Source::Lanes { .. }
            | resource::Source::LanePhi { .. } => {
                unreachable!("leaves are no phis, selects or per-lane choices")
            }
        };
        // Heaps hold dynamic resources, which no used entry lists; code
        // tables are no root parameter.
        if let Some(a) = a
            && a.param != resource::CODE
            && !matches!(
                p.layout[a.param].root,
                RootType::ResourceHeap | RootType::SamplerHeap
            )
        {
            traced.insert(p.layout[a.param].user_data);
        }
    }
    // Root constants are listed as a CBV, read straight from the SGPRs.
    traced.extend(
        r.params
            .iter()
            .map(|&(_, param, _)| &p.layout[param])
            .filter(|l| l.root == RootType::Constants)
            .map(|l| l.user_data),
    );
    let listed: HashSet<u8> = p.used.iter().map(|u| u.user_data).collect();
    t.used += p.used.len();
    // Immediate samplers are literals in the code: the distinct sampler
    // values (decoded) are matched against the listed entries, which do not
    // say which value is whose.
    let mut values: Vec<emit::StaticSampler> = Vec::new();
    for d in r
        .descriptors
        .iter()
        .filter(|d| d.role == resource::Role::Sampler)
    {
        for leaf in d.source.leaves() {
            if let resource::Source::Constant(words) = leaf
                && let Ok(w) = <[u32; 4]>::try_from(&words[..words.len().min(4)])
            {
                let s = emit::StaticSampler::from_words(w);
                if !values.contains(&s) {
                    values.push(s);
                }
            }
        }
    }
    // Engines often declare equal samplers at several registers, so equal
    // values may stand for several entries, but never more values than
    // entries.
    let immediate = p
        .used
        .iter()
        .filter(|u| u.root == RootType::ImmediateSampler)
        .count();
    let samplers_match = !values.is_empty() && values.len() <= immediate;
    let matched = |u: &&victory_shader::UsedResource| {
        if u.root == RootType::ImmediateSampler {
            samplers_match
        } else {
            traced.contains(&u.user_data)
        }
    };
    for u in p.used.iter().filter(|u| !matched(u)) {
        *t.untraced_used
            .entry(format!("{:?} via {:?}", u.kind, u.root))
            .or_default() += 1;
    }
    t.unlisted += traced.difference(&listed).count();
}

fn tally_structured(program: &ir::Program, s: &structure::Structured, t: &mut Tally) {
    t.structured += 1;
    for (block, guards) in program.blocks.iter().zip(&s.guards) {
        t.vector += block
            .insts
            .iter()
            .filter(|i| i.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for &g in guards.iter().flatten() {
            t.guarded += 1;
            let support = s.bools.support(g);
            t.opaque += usize::from(support.iter().any(|a| matches!(a, Atom::Opaque(_))));
        }
    }
    for exit in &s.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if s.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                t.uniform_branches += 1;
            } else {
                t.lane_branches += 1;
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    /// Shader dumps are game-derived, so a dump directory in the repo is refused.
    #[test]
    fn emit_dump_inside_repo_is_refused() {
        // SAFETY: no other test in this binary touches the environment.
        unsafe { std::env::set_var("VICTORY_EMIT_DUMP", env!("CARGO_MANIFEST_DIR")) };
        let missing = std::env::temp_dir().join("victory-translate-no-such-dir");
        let err = super::run(vec![missing], false, false, false, Some(1)).unwrap_err();
        // SAFETY: as above; unset so a later test's `run` is not refused.
        unsafe { std::env::remove_var("VICTORY_EMIT_DUMP") };
        assert!(
            matches!(
                err.downcast_ref(),
                Some(victory_core::PolicyError::InsideRepo { .. })
            ),
            "{err}"
        );
    }
}

/// `VICTORY_FOOTPRINT_STATS=1`: run the store footprint (`victory_shader::footprint`) on every
/// program and print what it could bound, to stderr (stdout stays what the comparison tools read).
fn footprint_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FOOTPRINT_STATS").is_some_and(|v| v == "1"))
}

/// Counts by name, for compute programs ("cs") and the others ("other").
static FOOT: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());

fn foot_tally(p: &NativeProgram) {
    use victory_shader::footprint::{Bind, Cause, Target, analyze_all};
    let kind = if p.stage == HwStage::Cs { "cs" } else { "other" };
    let mut local: BTreeMap<String, usize> = BTreeMap::new();
    let mut add = |name: &str, n: usize| *local.entry(format!("{kind} {name}")).or_default() += n;
    add("programs", 1);
    let Some((f, causes)) = analyze_all(p) else {
        add("programs the analysis does not run on", 1);
        foot_flush(local);
        return;
    };
    for (flag, name) in [
        (f.unbounded, "programs with an unbounded store"),
        (f.by_address, "programs with stores by address"),
        (f.unbounded_loads, "programs with an unbounded load"),
        (f.by_address_loads, "programs with loads by address"),
        (f.images_unknown, "programs with an image access not attributed"),
        (!f.stores.is_empty(), "programs with view stores"),
        (!f.loads.is_empty(), "programs with view loads"),
        (!f.image_reads.is_empty(), "programs reading images"),
        (!f.image_writes.is_empty(), "programs writing images"),
    ] {
        if flag {
            add(name, 1);
        }
    }
    let threads = match &p.io {
        victory_shader::native::StageIo::Cs(cs) => cs.threads,
        _ => [1, 1, 1],
    };
    let zero = |_: u8, _: u32| Some(0u32);
    let none = |_: u8, _: u32| None::<u32>;
    // Groups and constants known (a dispatch of 16 groups on each axis, constants 0) and not (indirect, unknown).
    let known = Bind { threads, groups: Some([16, 16, 16]), constants: &zero };
    let unknown = Bind { threads, groups: None, constants: &none };
    for (what, list, why, unbounded) in
        [("store", &f.stores, &causes.stores, f.unbounded), ("load", &f.loads, &causes.loads, f.unbounded_loads)]
    {
        let mut all_known = !list.is_empty() && !unbounded;
        for (access, cause) in list.iter().zip(why) {
            add(&format!("view {what}s"), 1);
            let to = match access.target {
                Target::Table { .. } => format!("view {what}s to a table entry"),
                Target::TableAny { .. } => format!("view {what}s to any entry of a table"),
                Target::Root { .. } => format!("view {what}s to a root view"),
            };
            add(&to, 1);
            if !access.offset.has_top() {
                add(&format!("view {what}s with an offset of thread ids, group ids, root constants and constants only"), 1);
                let mut uses = (false, false, false);
                foot_uses(&access.offset, &mut uses);
                add(
                    match uses {
                        (false, false, false) => "  of them constant",
                        (_, false, false) => "  of them by thread id",
                        (_, _, false) => "  of them by group id",
                        (_, _, true) => "  of them using root constants",
                    },
                    1,
                );
            } else {
                let why = match cause {
                    Some(Cause::Loaded) => "loaded value",
                    Some(Cause::Cyclic) => "loop-carried value",
                    Some(Cause::Op) => "operation not followed",
                    Some(Cause::Typed) => "typed or formatted access",
                    Some(Cause::Input) => "other register set by the hardware",
                    Some(Cause::Size) => "expression too big",
                    None => "(masked by a bounding operation)",
                };
                add(&format!("view {what}s with an offset not known: {why}"), 1);
            }
            if access.offset.eval(&known).is_some() {
                add(&format!("view {what}s bounded with groups and constants known"), 1);
            } else {
                all_known = false;
            }
            if access.offset.eval(&unknown).is_some() {
                add(&format!("view {what}s bounded with groups and constants not known"), 1);
            }
        }
        if all_known {
            add(&format!("programs whose every view {what} is bounded with groups and constants known"), 1);
        }
    }
    foot_flush(local);
}

fn foot_uses(e: &victory_shader::footprint::Expr, u: &mut (bool, bool, bool)) {
    use victory_shader::footprint::Expr;
    match e {
        Expr::Thread(_) => u.0 = true,
        Expr::Group(_) => u.1 = true,
        Expr::Root { .. } => u.2 = true,
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Shl(a, b)
        | Expr::Shr(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b)
        | Expr::Select(a, b) => {
            foot_uses(a, u);
            foot_uses(b, u);
        }
        Expr::Bfe(a, b, c) => {
            foot_uses(a, u);
            foot_uses(b, u);
            foot_uses(c, u);
        }
        Expr::Const(_) | Expr::Top => {}
    }
}

fn foot_flush(local: BTreeMap<String, usize>) {
    let mut total = FOOT.lock().unwrap_or_else(|e| e.into_inner());
    for (k, v) in local {
        *total.entry(k).or_default() += v;
    }
}

fn foot_print() {
    eprintln!("footprint statistics:");
    for (k, v) in FOOT.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        eprintln!("  {k:<110} {v}");
    }
}

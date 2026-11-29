//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`VICTORY_CONFIG`, else `./victory.toml`), then the default.
//! See `victory.example.toml` at the repository root.
//!
//! The default is [`Layout`]: one `victory-data` folder beside the game's
//! folder (so on the game's drive), or beside the program when no game is
//! known. Nothing defaults to the user profile (`%LOCALAPPDATA%`, `%APPDATA%`,
//! `%TEMP%`), which is on the system drive: a file goes there only if the
//! user names it.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

/// The folder every derived file goes to by default, beside the game's folder.
pub const DATA_FOLDER: &str = "victory-data";

/// Where the derived files go when the user named nothing: all under one
/// root, on the drive of the game (or of the program, with no game).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Layout {
    /// `<game folder>/../victory-data`.
    pub root: PathBuf,
    /// Shader and pipeline caches, the patched game image (all can be deleted at any time).
    pub cache: PathBuf,
    /// What the title keeps: per title id its storage, its saves, its temporary
    /// folder and `crashes.log`.
    pub data: PathBuf,
    /// NVIDIA's DLSS files (`nvidia-sdk/...`) and the fetcher's temporary files.
    pub home: PathBuf,
    /// Streamline's and NGX's own log and data files.
    pub logs: PathBuf,
    /// Reserved, and empty: the screenshot service (F12, `XAppCaptureTakeScreenshot`) saves in the `screenshots` folder beside
    /// the title's storage, so under `data` (`Title::screenshots`), which is on the game's drive as well.
    pub screenshots: PathBuf,
    /// The program's own temporary files (`TEMP` and `TMP` of the process).
    pub temp: PathBuf,
}

impl Layout {
    /// The layout for a game in `game_dir`: beside it, so on its drive, even
    /// if that is the system drive (the user chose it). With no game, beside
    /// `program_dir`. Pure: it reads neither the environment nor the disk.
    pub fn beside(game_dir: Option<&Path>, program_dir: &Path) -> Layout {
        let root = match game_dir {
            Some(game) => game
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(game),
            None => program_dir,
        }
        .join(DATA_FOLDER);
        Layout {
            cache: root.join("cache"),
            data: root.join("data"),
            home: root.join("home"),
            logs: root.join("logs"),
            screenshots: root.join("screenshots"),
            temp: root.join("temp"),
            root,
        }
    }

    /// Every folder of the layout but the root.
    pub fn folders(&self) -> [&Path; 6] {
        [
            &self.cache,
            &self.data,
            &self.home,
            &self.logs,
            &self.screenshots,
            &self.temp,
        ]
    }
}

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// The cache folder was named (`VICTORY_CACHE_DIR` or the config file),
    /// not the default of the [`Layout`]: NVIDIA's DLSS files then go beside
    /// it (`victory-home`), on its drive.
    pub cache_dir_named: bool,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// The data folder was named (`VICTORY_DATA_DIR` or the config file).
    pub data_dir_named: bool,
    /// Where every default goes (see [`Layout`]).
    pub layout: Layout,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = explicit_config_path(|k| std::env::var_os(k));
        let path = explicit
            .clone()
            .unwrap_or_else(|| PathBuf::from("victory.toml"));
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "VICTORY_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        let program_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .or_else(|| std::env::current_dir().ok())
            .context(
                "cannot find the program's folder; set VICTORY_CACHE_DIR and VICTORY_DATA_DIR",
            )?;
        Self::resolve(parsed.paths, source, |k| std::env::var_os(k), &program_dir)
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
        program_dir: &Path,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env("VICTORY_TEST_TITLES") {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.test_titles,
        };
        let game_dir = env_path("VICTORY_GAME_DIR").or(file.game_dir);
        // A relative game folder is made absolute (no disk access), so that its parent is the real one.
        let absolute_game = game_dir
            .as_deref()
            .map(|g| std::path::absolute(g).unwrap_or_else(|_| g.to_path_buf()));
        let layout = Layout::beside(absolute_game.as_deref(), program_dir);
        let named_cache = env_path("VICTORY_CACHE_DIR").or(file.cache_dir);
        let named_data = env_path("VICTORY_DATA_DIR").or(file.data_dir);
        let (cache_dir_named, data_dir_named) = (named_cache.is_some(), named_data.is_some());
        let cache_dir = named_cache.unwrap_or_else(|| layout.cache.clone());
        let data_dir = named_data.unwrap_or_else(|| layout.data.clone());
        Ok(Config {
            game_dir,
            cache_dir,
            cache_dir_named,
            data_dir,
            data_dir_named,
            layout,
            test_titles,
            source,
        })
    }

    /// The game in `game` is the one being run and none was configured: the
    /// layout goes beside it (so on its drive) instead of beside the program,
    /// for every folder the user did not name.
    pub fn use_game_dir(&mut self, game: &Path) {
        let game = std::path::absolute(game).unwrap_or_else(|_| game.to_path_buf());
        self.layout = Layout::beside(Some(&game), Path::new(""));
        if !self.cache_dir_named {
            self.cache_dir = self.layout.cache.clone();
        }
        if !self.data_dir_named {
            self.data_dir = self.layout.data.clone();
        }
        self.game_dir.get_or_insert(game);
    }

    /// The game directory, or a helpful error if it is not configured.
    pub fn require_game_dir(&self) -> Result<&Path> {
        self.game_dir.as_deref().context(
            "no game directory configured: set VICTORY_GAME_DIR or [paths].game_dir in \
             victory.toml (see victory.example.toml)",
        )
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }

    /// The folder NVIDIA's DLSS files are in when neither `VICTORY_HOME` nor
    /// `VICTORY_STREAMLINE_DIR` says: the layout's `home`, unless the cache
    /// folder was named (then `victory-home` beside it).
    pub fn default_home(&self) -> Option<&Path> {
        (!self.cache_dir_named).then_some(self.layout.home.as_path())
    }

    /// The lines that say where the files go (printed at the start): one, and
    /// a second if the cache or the data are on the system drive (`system`:
    /// the `SystemDrive` variable), saying how to move them.
    pub fn where_files_go(&self, system: Option<&OsStr>) -> Vec<String> {
        let home = self.default_home().map_or_else(
            || "beside the cache folder".to_owned(),
            |h| h.display().to_string(),
        );
        let mut lines = vec![format!(
            "files          cache {}, data and saves {}, DLSS files {}, logs {}, temporary {}",
            self.cache_dir.display(),
            self.data_dir.display(),
            home,
            self.layout.logs.display(),
            self.layout.temp.display()
        )];
        if [&self.cache_dir, &self.data_dir]
            .into_iter()
            .any(|p| on_system_drive(p, system))
        {
            lines.push(
                "files          these are on the system drive: VICTORY_CACHE_DIR and VICTORY_DATA_DIR name another place"
                    .to_owned(),
            );
        }
        lines
    }

    /// Folders an earlier version made under the user profile (`local`: its
    /// `%LOCALAPPDATA%`) that still exist (`exists`), each with where the
    /// same files go now. Nothing reads them any more; this is for one line
    /// that says so, so that saves are not lost unseen.
    pub fn earlier_folders(
        &self,
        local: Option<&Path>,
        exists: impl Fn(&Path) -> bool,
    ) -> Vec<(PathBuf, PathBuf)> {
        let Some(local) = local else {
            return Vec::new();
        };
        let old = local.join("victory");
        [("data", &self.data_dir), ("cache", &self.cache_dir)]
            .into_iter()
            .map(|(name, now)| (old.join(name), now.clone()))
            .filter(|(old, now)| old != now && exists(old))
            .collect()
    }

    /// Where the program's `TEMP` and `TMP` go: the layout's `temp` if they
    /// are unset or on the system drive (`system`), else `None` (they stay).
    pub fn temp_redirect(
        &self,
        temp: Option<&OsStr>,
        tmp: Option<&OsStr>,
        system: Option<&OsStr>,
    ) -> Option<&Path> {
        let off_system = |v: Option<&OsStr>| {
            v.is_some_and(|v| !v.is_empty() && !on_system_drive(Path::new(v), system))
        };
        (!(off_system(temp) && off_system(tmp))).then_some(self.layout.temp.as_path())
    }
}

/// What [`copy_earlier_saves`] copied.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Copied {
    pub files: u64,
    pub bytes: u64,
}

/// The folders of a title, inside its folder of the data folder, that a player cannot get back (the temporary
/// folder and `crashes.log` are not among them).
const KEPT_FOLDERS: [&str; 2] = ["saves", "storage"];

/// Copies the saves and the storage of every title from an earlier version's data folder `old` (under the user
/// profile) into `new`, for a folder that is missing or empty there: nothing already in `new` is overwritten and
/// nothing in `old` is touched or deleted. A folder is copied under a temporary name and renamed when it is whole,
/// so that a failure in the middle leaves nothing that looks like a save and the next start tries again.
pub fn copy_earlier_saves(old: &Path, new: &Path) -> std::io::Result<Copied> {
    let mut done = Copied::default();
    for title in std::fs::read_dir(old)? {
        let title = title?;
        if !title.file_type()?.is_dir() {
            continue;
        }
        for name in KEPT_FOLDERS {
            let from = title.path().join(name);
            let to = new.join(title.file_name()).join(name);
            if !from.is_dir() || !empty_or_missing(&to)? {
                continue;
            }
            let staging = to.with_file_name(format!("{name}.migrating"));
            if staging.exists() {
                std::fs::remove_dir_all(&staging)?;
            }
            let part = match copy_tree(&from, &staging) {
                Ok(part) => part,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&staging);
                    return Err(e);
                }
            };
            if to.exists() {
                std::fs::remove_dir(&to)?;
            }
            std::fs::rename(&staging, &to)?;
            done.files += part.files;
            done.bytes += part.bytes;
        }
    }
    Ok(done)
}

fn empty_or_missing(dir: &Path) -> std::io::Result<bool> {
    match std::fs::read_dir(dir) {
        Ok(mut entries) => Ok(entries.next().is_none()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(e) => Err(e),
    }
}

/// Copies the files of `from` (and its folders) into `to`, one file at a time.
fn copy_tree(from: &Path, to: &Path) -> std::io::Result<Copied> {
    std::fs::create_dir_all(to)?;
    let mut done = Copied::default();
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            let inner = copy_tree(&entry.path(), &target)?;
            done.files += inner.files;
            done.bytes += inner.bytes;
        } else if kind.is_file() {
            done.bytes += std::fs::copy(entry.path(), &target)?;
            done.files += 1;
        }
    }
    Ok(done)
}

/// Whether `path` is on the drive named by `system` (`SystemDrive`, such as `C:`).
pub fn on_system_drive(path: &Path, system: Option<&OsStr>) -> bool {
    let path = path.to_string_lossy();
    let path = path.strip_prefix(r"\\?\").unwrap_or(&path);
    let Some(system) = system.map(|s| s.to_string_lossy()) else {
        return false;
    };
    let (path, system) = (path.as_bytes(), system.as_bytes());
    system.len() >= 2 && path.len() >= 2 && path[..2].eq_ignore_ascii_case(&system[..2])
}

/// The config file explicitly named by the environment, if any. An empty
/// `VICTORY_CONFIG` means unset, like the other path variables.
fn explicit_config_path(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    env("VICTORY_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| {
        format!(
            "creating {} (if this folder cannot be written, set VICTORY_CACHE_DIR and VICTORY_DATA_DIR to folders you can write to)",
            dir.display()
        )
    })?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn resolve(file: FilePaths, env: impl Fn(&str) -> Option<OsString>) -> Config {
        Config::resolve(file, None, env, Path::new("program")).unwrap()
    }

    #[test]
    fn environment_overrides_file() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = resolve(file, env);
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(OsString::new);
        let cfg = resolve(file, env);
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(OsString::new);
        let cfg = resolve(file, env);
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(|| value.clone());
        let cfg = resolve(FilePaths::default(), env);
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn empty_config_env_is_ignored() {
        let empty = |k: &str| (k == "VICTORY_CONFIG").then(OsString::new);
        assert_eq!(explicit_config_path(empty), None);
        let set = |k: &str| (k == "VICTORY_CONFIG").then(|| OsString::from("custom.toml"));
        assert_eq!(
            explicit_config_path(set),
            Some(PathBuf::from("custom.toml"))
        );
    }

    #[test]
    fn a_named_cache_folder_is_marked_and_the_default_is_not() {
        let named = |k: &str| (k == "VICTORY_CACHE_DIR").then(|| OsString::from("elsewhere"));
        let cfg = resolve(FilePaths::default(), named);
        assert!(cfg.cache_dir_named);
        assert!(!cfg.data_dir_named);
        let file = FilePaths {
            data_dir: Some("in-file".into()),
            cache_dir: Some("in-file".into()),
            ..Default::default()
        };
        let cfg = resolve(file, |_| None);
        assert!(cfg.cache_dir_named && cfg.data_dir_named);
        let cfg = resolve(FilePaths::default(), |_| None);
        assert!(!cfg.cache_dir_named && !cfg.data_dir_named);
    }

    #[test]
    fn the_layout_is_beside_the_game_folder() {
        let program = Path::new("program");
        let l = Layout::beside(Some(Path::new("games").join("dump").as_path()), program);
        assert_eq!(l.root, Path::new("games").join(DATA_FOLDER));
        for f in l.folders() {
            assert!(f.starts_with(&l.root), "{}", f.display());
            assert_ne!(f, l.root);
        }
        // All seven are different folders.
        let mut all: Vec<&Path> = l.folders().into();
        all.push(&l.root);
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 7);
        // No game known: beside the program.
        let none = Layout::beside(None, program);
        assert_eq!(none.root, program.join(DATA_FOLDER));
        assert_eq!(none.cache, program.join(DATA_FOLDER).join("cache"));
    }

    #[test]
    fn a_game_folder_with_no_parent_keeps_its_data_inside_it() {
        let root = if cfg!(windows) { r"D:\" } else { "/" };
        let l = Layout::beside(Some(Path::new(root)), Path::new("program"));
        assert_eq!(l.root, Path::new(root).join(DATA_FOLDER));
    }

    /// Everything the exe derives, whatever the user profile says.
    #[cfg(windows)]
    #[test]
    fn a_game_on_another_drive_keeps_every_file_there_and_none_in_the_profile() {
        let profile = r"C:\Users\someone\AppData\Local";
        let env = |k: &str| {
            match k {
                "VICTORY_GAME_DIR" => Some(r"D:\Games\Dump"),
                "LOCALAPPDATA" => Some(profile),
                "APPDATA" => Some(r"C:\Users\someone\AppData\Roaming"),
                "USERPROFILE" => Some(r"C:\Users\someone"),
                "TEMP" | "TMP" => Some(r"C:\Users\someone\AppData\Local\Temp"),
                "HOME" | "XDG_CACHE_HOME" => Some(r"C:\Users\someone"),
                _ => None,
            }
            .map(OsString::from)
        };
        // The program itself is on C: and the working folder is the profile: neither matters.
        let cfg = Config::resolve(
            FilePaths::default(),
            None,
            env,
            Path::new(r"C:\Users\someone\Downloads\victory"),
        )
        .unwrap();
        let mut all = vec![cfg.cache_dir.clone(), cfg.data_dir.clone()];
        all.extend(cfg.layout.folders().map(Path::to_path_buf));
        all.push(cfg.layout.root.clone());
        for p in &all {
            assert!(p.starts_with(r"D:\Games\victory-data"), "{}", p.display());
            assert!(!p.starts_with(r"C:\Users"), "{}", p.display());
            assert!(!p.to_string_lossy().to_lowercase().contains("appdata"));
        }
        assert_eq!(
            cfg.default_home(),
            Some(Path::new(r"D:\Games\victory-data\home"))
        );
        // Nothing says it is on the system drive, and nothing earlier is announced from the empty profile.
        let c = Some(OsStr::new("C:"));
        assert_eq!(cfg.where_files_go(c).len(), 1);
        assert!(
            cfg.earlier_folders(Some(Path::new(profile)), |_| false)
                .is_empty()
        );
        // The process' temporary folder is moved off the profile, and left alone elsewhere.
        let (temp, tmp) = (
            OsStr::new(r"C:\Users\someone\AppData\Local\Temp"),
            OsStr::new(r"G:\Temp"),
        );
        assert_eq!(
            cfg.temp_redirect(Some(temp), Some(tmp), c),
            Some(Path::new(r"D:\Games\victory-data\temp"))
        );
        assert_eq!(
            cfg.temp_redirect(None, None, c),
            Some(cfg.layout.temp.as_path())
        );
        assert_eq!(cfg.temp_redirect(Some(tmp), Some(tmp), c), None);
    }

    /// A game on the system drive stays where the user put it: beside the game, with one line saying so.
    #[cfg(windows)]
    #[test]
    fn a_game_on_the_system_drive_is_kept_beside_the_game_and_said_so() {
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(|| OsString::from(r"C:\Games\Dump"));
        let cfg = resolve(FilePaths::default(), env);
        assert_eq!(cfg.cache_dir, Path::new(r"C:\Games\victory-data\cache"));
        let lines = cfg.where_files_go(Some(OsStr::new("C:")));
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].contains(r"C:\Games\victory-data\data"),
            "{}",
            lines[0]
        );
        assert!(lines[1].contains("system drive"));
    }

    #[test]
    fn named_folders_win_over_the_layout_and_the_home_follows_the_cache() {
        let env = |k: &str| {
            match k {
                "VICTORY_GAME_DIR" => Some("games/dump"),
                "VICTORY_CACHE_DIR" => Some("elsewhere/cache"),
                _ => None,
            }
            .map(OsString::from)
        };
        let cfg = resolve(FilePaths::default(), env);
        assert_eq!(cfg.cache_dir, Path::new("elsewhere/cache"));
        assert!(cfg.data_dir.starts_with(&cfg.layout.root));
        assert_eq!(cfg.default_home(), None);
    }

    #[test]
    fn the_game_being_run_places_the_layout_when_none_was_configured() {
        let mut cfg = resolve(FilePaths::default(), |_| None);
        assert!(
            cfg.cache_dir
                .starts_with(Path::new("program").join(DATA_FOLDER))
        );
        let game = std::path::absolute(Path::new("games").join("dump")).unwrap();
        cfg.use_game_dir(&game);
        let root = game.parent().unwrap().join(DATA_FOLDER);
        assert_eq!(cfg.cache_dir, root.join("cache"));
        assert_eq!(cfg.data_dir, root.join("data"));
        assert_eq!(cfg.default_home(), Some(root.join("home").as_path()));
        assert_eq!(cfg.game_dir, Some(game));
        // A folder the user named stays.
        let named = |k: &str| (k == "VICTORY_DATA_DIR").then(|| OsString::from("mine"));
        let mut cfg = resolve(FilePaths::default(), named);
        cfg.use_game_dir(Path::new("games").join("dump").as_path());
        assert_eq!(cfg.data_dir, Path::new("mine"));
        assert!(cfg.cache_dir.starts_with(&cfg.layout.root));
    }

    #[test]
    fn the_earlier_profile_folders_are_announced_only_if_they_exist() {
        let cfg = resolve(FilePaths::default(), |_| None);
        let local = Path::new("local");
        let old_data = local.join("victory").join("data");
        let found = cfg.earlier_folders(Some(local), |p| p == old_data);
        assert_eq!(found, vec![(old_data, cfg.data_dir.clone())]);
        assert!(cfg.earlier_folders(None, |_| true).is_empty());
        // The user named the old place themselves: not "earlier".
        let named = |k: &str| {
            (k == "VICTORY_DATA_DIR").then(|| local.join("victory").join("data").into_os_string())
        };
        let cfg = resolve(FilePaths::default(), named);
        assert!(
            cfg.earlier_folders(Some(local), |p| p.ends_with("data"))
                .is_empty()
        );
    }

    #[test]
    fn earlier_saves_are_copied_once_and_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let (old, new) = (dir.path().join("old"), dir.path().join("new"));
        let write = |p: &Path, text: &str| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        write(&old.join("7952987A/saves/xuid/scid/slot/blob"), "autosave");
        write(&old.join("7952987A/saves/profile"), "profile");
        write(&old.join("7952987A/storage/settings"), "settings");
        write(&old.join("7952987A/temp/scratch"), "not kept");
        write(&old.join("7952987A/crashes.log"), "not kept");
        write(&old.join("loose-file"), "not a title");
        let copied = copy_earlier_saves(&old, &new).unwrap();
        assert_eq!(copied.files, 3);
        assert_eq!(
            copied.bytes,
            ("autosave".len() + "profile".len() + "settings".len()) as u64
        );
        let blob = new.join("7952987A/saves/xuid/scid/slot/blob");
        assert_eq!(std::fs::read_to_string(&blob).unwrap(), "autosave");
        assert_eq!(
            std::fs::read_to_string(new.join("7952987A/storage/settings")).unwrap(),
            "settings"
        );
        assert!(!new.join("7952987A/temp").exists());
        assert!(!new.join("7952987A/crashes.log").exists());
        assert!(!new.join("7952987A/saves.migrating").exists());
        // The earlier folder is left as it was.
        assert!(old.join("7952987A/saves/profile").is_file());
        // A second start finds the saves there and copies nothing; what the new version wrote is not overwritten.
        write(&blob, "newer");
        assert_eq!(copy_earlier_saves(&old, &new).unwrap(), Copied::default());
        assert_eq!(std::fs::read_to_string(&blob).unwrap(), "newer");
        // An empty folder of the new version is filled; a leftover of a failed copy is cleared.
        std::fs::remove_dir_all(new.join("7952987A/storage")).unwrap();
        std::fs::create_dir_all(new.join("7952987A/storage")).unwrap();
        write(&new.join("7952987A/storage.migrating/half"), "x");
        let again = copy_earlier_saves(&old, &new).unwrap();
        assert_eq!(again.files, 1);
        assert!(new.join("7952987A/storage/settings").is_file());
        assert!(!new.join("7952987A/storage/half").exists());
        assert!(!new.join("7952987A/storage.migrating").exists());
        // No earlier folder at all is an error the caller can name, not a panic.
        assert!(copy_earlier_saves(&dir.path().join("missing"), &new).is_err());
    }

    #[test]
    fn the_system_drive_is_told_from_the_others() {
        let c = Some(OsStr::new("C:"));
        assert!(on_system_drive(Path::new(r"C:\Users\me\saves"), c));
        assert!(on_system_drive(Path::new(r"c:\Users\me\saves"), c));
        assert!(on_system_drive(Path::new(r"\\?\C:\Users\me\saves"), c));
        assert!(!on_system_drive(Path::new(r"G:\victory-data\data"), c));
        assert!(!on_system_drive(Path::new(r"\\?\G:\victory-data"), c));
        assert!(!on_system_drive(Path::new(r"C:\saves"), None));
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../victory.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }
}

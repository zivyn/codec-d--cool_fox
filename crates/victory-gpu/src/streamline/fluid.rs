//! The fluid mode: DLSS Frame Generation on by default for a player on an RTX
//! 40 series (or later) card, with the settings it was validated with.
//! Pure: nothing here reads the environment, the file system, DXGI or
//! Streamline; `streamline` finds the facts out and passes them in, so every
//! rule is a test.
//!
//! On the test PC (RTX 4060, 8 GB) frame generation showed 22.8 frames a
//! second of 11.4 rendered (2.00 shown for each one, no rendered-ms cost) with
//! the title's window in front, and needed room in the card's memory: the
//! textures kept dense (`VICTORY_POOL_COMPACT=1`, `VICTORY_BETWEEN_FIT=1`), a
//! smaller share of the budget for textures (`VICTORY_TEXTURE_ROOM_PERCENT=80`)
//! and the budget that keeps what DLSS and frame generation take out of the
//! textures' room (`VICTORY_FRAMEGEN_BUDGET`, automatic with frame generation).
//! Peak use was 6.8 to 7.0 GB of a budget of 7.2 GB, with no out-of-memory
//! answer from the card. Those settings were checked only with frame
//! generation on, so they are on with it and with nothing else.
//!
//! The mode is on when ALL hold, and otherwise off with one line (on the
//! start's output):
//!
//! - `VICTORY_FRAMEGEN` is unset (`1` is the old, explicit way: nothing of
//!   the rest is done for it; `0` turns the whole mode off, with no line);
//!   no AMD frame generation was asked for;
//! - DLSS Super Resolution is on by the automatic choice (`choose`), not
//!   forced and not off: whoever sets `VICTORY_DLSS` is choosing for
//!   themselves;
//! - NVIDIA's frame generation files are in place ([`FG_FILES`]);
//! - the line of submissions is on (frame generation presents from it);
//! - the card's memory budget is at least [`MIN_BUDGET_MB`] (or
//!   `VICTORY_FLUID_MIN_VRAM_MB`);
//! - Streamline says this GPU runs Super Resolution, frame generation and
//!   Reflex (RTX 40 and later is ITS answer, never the card's name).
//!
//! Before Streamline is told what to load only the first five are known
//! ([`Step::Load`]); after its feature check the last one is ([`Step::On`]).

use super::choose::Switch;

/// The files frame generation adds to Super Resolution's ([`super::choose::SR_FILES`]): its
/// plugin, Reflex and the latency markers it needs, and NVIDIA's model.
pub const FG_FILES: [&str; 4] = [
    "sl.dlss_g.dll",
    "sl.reflex.dll",
    "sl.pcl.dll",
    "nvngx_dlssg.dll",
];

/// The least memory budget (MB, as the system gives the process) the mode is
/// on for. The run that passed had 7,189 MB and used 6,762 to 6,998 MB at
/// its peak; the floor is 90 % of that budget: under it the textures'
/// room (80 % of the budget, less what DLSS and frame generation keep) would
/// cost the picture its texture detail in a title that is short of memory on
/// 8 GB already. A 6 GB card (a budget near 5.4 GB) is off, an 8 GB one on.
pub const MIN_BUDGET_MB: u64 = 6500;

/// What the mode sets for the run, besides frame generation itself and its
/// memory budget (`VICTORY_FRAMEGEN_BUDGET` is automatic with frame
/// generation): each is a default that the environment's value (`=0`) wins over.
pub const COMPANIONS: &[(&str, &str)] = &[
    ("VICTORY_POOL_COMPACT", "1"),
    ("VICTORY_BETWEEN_FIT", "1"),
    ("VICTORY_TEXTURE_ROOM_PERCENT", "80"),
];

/// What is known before and after Streamline's feature check.
#[derive(Clone, Debug)]
pub struct Facts<'a> {
    /// `VICTORY_FRAMEGEN`.
    pub framegen: Switch,
    /// `VICTORY_FSR_FRAMEGEN=1` (AMD's frame generation was asked for).
    pub fsr_asked: bool,
    /// `VICTORY_DLSS`.
    pub dlss: Switch,
    /// Super Resolution is tried (the automatic choice said so).
    pub sr_tried: bool,
    /// Which of [`FG_FILES`] are not in the folder.
    pub files_missing: &'a [&'static str],
    /// The line of submissions is on (`VICTORY_THIN`, on by default).
    pub line: bool,
    /// The card's memory budget now, MB; `None` if it could not be read.
    pub budget_mb: Option<u64>,
    /// The floor for it.
    pub min_mb: u64,
    /// After Streamline's feature check: what it said of Super Resolution,
    /// and of frame generation and Reflex (the first reason it gave, if not).
    pub checked: Option<Checked>,
}

/// Streamline's answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub sr: bool,
    pub framegen: Result<(), String>,
}

/// Why the mode is off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// `VICTORY_FRAMEGEN=0`: theirs, no line.
    Switched,
    /// `VICTORY_FRAMEGEN=1`: frame generation as asked, the mode is not it, no line.
    Explicit,
    /// AMD frame generation was asked for: theirs, no line.
    FsrAsked,
    /// `VICTORY_DLSS=0`: theirs, no line.
    SrSwitchedOff,
    /// `VICTORY_DLSS=1`.
    SrForced,
    /// Super Resolution is not tried or not supported; its own line says why.
    NoSr,
    NoFiles(Vec<&'static str>),
    NoLine,
    BudgetUnknown,
    SmallBudget {
        mb: u64,
        min: u64,
    },
    /// Streamline: no frame generation here (the first reason it gave).
    NotSupported(String),
}

/// What to do next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Ask Streamline for frame generation (and Reflex) as well, then check.
    Load,
    /// On.
    On,
    Off(Reason),
}

/// The decision (see the module's text).
pub fn decide(f: &Facts) -> Step {
    match f.framegen {
        Switch::Off => return Step::Off(Reason::Switched),
        Switch::On => return Step::Off(Reason::Explicit),
        Switch::Auto => {}
    }
    if f.fsr_asked {
        return Step::Off(Reason::FsrAsked);
    }
    match f.dlss {
        Switch::Off => return Step::Off(Reason::SrSwitchedOff),
        Switch::On => return Step::Off(Reason::SrForced),
        Switch::Auto if !f.sr_tried => return Step::Off(Reason::NoSr),
        Switch::Auto => {}
    }
    if !f.files_missing.is_empty() {
        return Step::Off(Reason::NoFiles(f.files_missing.to_vec()));
    }
    if !f.line {
        return Step::Off(Reason::NoLine);
    }
    match f.budget_mb {
        None => return Step::Off(Reason::BudgetUnknown),
        Some(mb) if mb < f.min_mb => return Step::Off(Reason::SmallBudget { mb, min: f.min_mb }),
        Some(_) => {}
    }
    match &f.checked {
        None => Step::Load,
        Some(Checked { sr: false, .. }) => Step::Off(Reason::NoSr),
        Some(Checked {
            framegen: Err(why), ..
        }) => Step::Off(Reason::NotSupported(why.clone())),
        Some(Checked {
            framegen: Ok(()), ..
        }) => Step::On,
    }
}

/// The one line that says why the mode is off, if the player should read one
/// (their own switches, and Super Resolution's own reasons, have none).
pub fn off_line(reason: &Reason, dir: &std::path::Path) -> Option<String> {
    let ask = "VICTORY_FRAMEGEN=1 asks for frame generation anyway";
    Some(match reason {
        Reason::Switched
        | Reason::Explicit
        | Reason::FsrAsked
        | Reason::SrSwitchedOff
        | Reason::NoSr => return None,
        Reason::SrForced => format!(
            "Fluid mode (DLSS Frame Generation) is off: it follows the automatic choice of DLSS Super Resolution, and VICTORY_DLSS=1 was set; {ask}"
        ),
        Reason::NoFiles(files) => format!(
            "Fluid mode (DLSS Frame Generation) is off: NVIDIA's files are not in {} ({} missing). Play-VIctory.cmd get-dlss fetches them",
            dir.display(),
            files.join(", ")
        ),
        Reason::NoLine => format!(
            "Fluid mode (DLSS Frame Generation) is off: it needs the line of submissions (VICTORY_THIN=1, the default); {ask}"
        ),
        Reason::BudgetUnknown => {
            "Fluid mode (DLSS Frame Generation) is off: the card's memory budget could not be read"
                .into()
        }
        Reason::SmallBudget { mb, min } => format!(
            "Fluid mode (DLSS Frame Generation) is off: the card's memory budget is {mb} MB, under the {min} MB it needs (VICTORY_FLUID_MIN_VRAM_MB changes the floor; {ask})"
        ),
        Reason::NotSupported(why) => format!(
            "Fluid mode (DLSS Frame Generation) is off: this GPU does not run it ({why}; it needs an RTX 40 series or later, and hardware-accelerated GPU scheduling on)"
        ),
    })
}

/// The line for the mode being on.
pub fn on_line(times: u32) -> String {
    format!(
        "Fluid mode is on: DLSS Frame Generation shows {times} frames for each one the title renders, with the card's memory kept dense for it \
         (it adds latency at a low frame rate). Ctrl+Shift+F5 turns frame generation off and on; VICTORY_FRAMEGEN=0 turns the mode off"
    )
}

/// The floor: `VICTORY_FLUID_MIN_VRAM_MB` if it is a number, else [`MIN_BUDGET_MB`].
pub fn min_budget(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(MIN_BUDGET_MB)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> Facts<'static> {
        Facts {
            framegen: Switch::Auto,
            fsr_asked: false,
            dlss: Switch::Auto,
            sr_tried: true,
            files_missing: &[],
            line: true,
            budget_mb: Some(7189),
            min_mb: MIN_BUDGET_MB,
            checked: None,
        }
    }

    fn checked(sr: bool, framegen: Result<(), &str>) -> Option<Checked> {
        Some(Checked {
            sr,
            framegen: framegen.map_err(str::to_owned),
        })
    }

    #[test]
    fn the_validated_card_loads_frame_generation_then_is_on() {
        assert_eq!(decide(&facts()), Step::Load);
        let after = Facts {
            checked: checked(true, Ok(())),
            ..facts()
        };
        assert_eq!(decide(&after), Step::On);
    }

    #[test]
    fn the_floor_is_under_the_validated_budget_and_over_a_six_gigabyte_card() {
        assert!(
            MIN_BUDGET_MB < 7189,
            "the run that passed had a budget of 7,189 MB"
        );
        assert!(
            MIN_BUDGET_MB > 5600,
            "a 6 GB card's budget is near 5,400 MB"
        );
        let at = |mb| Facts {
            budget_mb: Some(mb),
            ..facts()
        };
        assert_eq!(decide(&at(MIN_BUDGET_MB)), Step::Load);
        assert_eq!(decide(&at(11_000)), Step::Load);
        assert_eq!(
            decide(&at(MIN_BUDGET_MB - 1)),
            Step::Off(Reason::SmallBudget {
                mb: MIN_BUDGET_MB - 1,
                min: MIN_BUDGET_MB
            })
        );
        assert_eq!(
            decide(&at(5400)),
            Step::Off(Reason::SmallBudget {
                mb: 5400,
                min: MIN_BUDGET_MB
            })
        );
        // A budget that could not be read is no budget: off, with a line.
        let unknown = Facts {
            budget_mb: None,
            ..facts()
        };
        assert_eq!(decide(&unknown), Step::Off(Reason::BudgetUnknown));
        // The floor is changeable.
        let lowered = Facts {
            budget_mb: Some(5400),
            min_mb: 5000,
            ..facts()
        };
        assert_eq!(decide(&lowered), Step::Load);
    }

    #[test]
    fn the_floor_variable_is_a_number_or_the_default() {
        assert_eq!(min_budget(None), MIN_BUDGET_MB);
        assert_eq!(min_budget(Some("")), MIN_BUDGET_MB);
        assert_eq!(min_budget(Some("lots")), MIN_BUDGET_MB);
        assert_eq!(min_budget(Some(" 5000 ")), 5000);
        assert_eq!(min_budget(Some("0")), 0);
    }

    #[test]
    fn the_players_own_switches_win_and_say_nothing() {
        let dir = std::path::Path::new(r"D:\home");
        for (f, reason) in [
            (
                Facts {
                    framegen: Switch::Off,
                    ..facts()
                },
                Reason::Switched,
            ),
            (
                Facts {
                    framegen: Switch::On,
                    ..facts()
                },
                Reason::Explicit,
            ),
            (
                Facts {
                    fsr_asked: true,
                    ..facts()
                },
                Reason::FsrAsked,
            ),
            (
                Facts {
                    dlss: Switch::Off,
                    ..facts()
                },
                Reason::SrSwitchedOff,
            ),
        ] {
            assert_eq!(decide(&f), Step::Off(reason.clone()));
            assert_eq!(off_line(&reason, dir), None, "{reason:?}");
        }
        // `VICTORY_FRAMEGEN=0` beats everything, also after a check that said yes.
        let off_after = Facts {
            framegen: Switch::Off,
            checked: checked(true, Ok(())),
            ..facts()
        };
        assert_eq!(decide(&off_after), Step::Off(Reason::Switched));
        // So does `=1`: the mode is not what it asked for.
        let explicit = Facts {
            framegen: Switch::On,
            checked: checked(true, Ok(())),
            ..facts()
        };
        assert_eq!(decide(&explicit), Step::Off(Reason::Explicit));
    }

    #[test]
    fn it_follows_the_automatic_choice_of_super_resolution_only() {
        // Forced on: the player chose for themselves; one line says how to ask for frame generation.
        let forced = Facts {
            dlss: Switch::On,
            ..facts()
        };
        assert_eq!(decide(&forced), Step::Off(Reason::SrForced));
        let line = off_line(&Reason::SrForced, std::path::Path::new("x")).unwrap();
        assert!(line.contains("VICTORY_FRAMEGEN=1"), "{line}");
        // Not tried (not an NVIDIA adapter, no files, the Series X profile): Super Resolution's
        // own line says so, the mode adds none.
        let not_tried = Facts {
            sr_tried: false,
            ..facts()
        };
        assert_eq!(decide(&not_tried), Step::Off(Reason::NoSr));
        assert_eq!(off_line(&Reason::NoSr, std::path::Path::new("x")), None);
        // Tried, and Streamline then said no to it: also off.
        let sr_no = Facts {
            checked: checked(false, Ok(())),
            ..facts()
        };
        assert_eq!(decide(&sr_no), Step::Off(Reason::NoSr));
    }

    #[test]
    fn missing_files_the_line_and_the_card_each_turn_it_off_with_one_line() {
        let dir = std::path::Path::new(r"D:\home\nvidia-sdk\Streamline\bin\x64");
        let missing = ["sl.dlss_g.dll", "nvngx_dlssg.dll"];
        let no_files = Facts {
            files_missing: &missing,
            ..facts()
        };
        let reason = Reason::NoFiles(missing.to_vec());
        assert_eq!(decide(&no_files), Step::Off(reason.clone()));
        let line = off_line(&reason, dir).unwrap();
        assert!(
            line.contains("sl.dlss_g.dll, nvngx_dlssg.dll") && line.contains(r"D:\home"),
            "{line}"
        );
        assert_eq!(
            decide(&Facts {
                line: false,
                ..facts()
            }),
            Step::Off(Reason::NoLine)
        );
        let gtx = Facts {
            checked: checked(true, Err("not supported on this adapter (2)")),
            ..facts()
        };
        let reason = Reason::NotSupported("not supported on this adapter (2)".into());
        assert_eq!(decide(&gtx), Step::Off(reason.clone()));
        let line = off_line(&reason, dir).unwrap();
        assert!(line.contains("RTX 40"), "{line}");
        for r in [
            Reason::NoFiles(vec!["x"]),
            Reason::NoLine,
            Reason::BudgetUnknown,
            Reason::SmallBudget {
                mb: 5400,
                min: 6500,
            },
            reason,
            Reason::SrForced,
        ] {
            let line = off_line(&r, dir).unwrap();
            assert!(
                !line.contains('\n') && line.starts_with("Fluid mode"),
                "{line}"
            );
        }
    }

    #[test]
    fn what_is_missing_is_found_before_the_budget_and_the_budget_before_streamline() {
        // The order of the reasons is the order of the cost: nothing is loaded for a card that is short of memory.
        let all = Facts {
            files_missing: &["sl.pcl.dll"],
            line: false,
            budget_mb: Some(100),
            ..facts()
        };
        assert_eq!(decide(&all), Step::Off(Reason::NoFiles(vec!["sl.pcl.dll"])));
        let two = Facts {
            line: false,
            budget_mb: Some(100),
            ..facts()
        };
        assert_eq!(decide(&two), Step::Off(Reason::NoLine));
        let short = Facts {
            budget_mb: Some(100),
            checked: checked(true, Ok(())),
            ..facts()
        };
        assert_eq!(
            decide(&short),
            Step::Off(Reason::SmallBudget {
                mb: 100,
                min: MIN_BUDGET_MB
            })
        );
    }

    #[test]
    fn the_companions_are_what_the_validated_run_set() {
        assert_eq!(
            COMPANIONS,
            [
                ("VICTORY_POOL_COMPACT", "1"),
                ("VICTORY_BETWEEN_FIT", "1"),
                ("VICTORY_TEXTURE_ROOM_PERCENT", "80")
            ]
        );
        // Each has an `=0` (or other value) from the environment over it, and none is frame generation's own switch.
        let mut names: Vec<_> = COMPANIONS.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), COMPANIONS.len());
        assert!(
            COMPANIONS
                .iter()
                .all(|(n, _)| !n.starts_with("VICTORY_FRAMEGEN") && !n.contains("DLSS"))
        );
    }

    #[test]
    fn the_files_of_frame_generation_are_not_those_of_super_resolution() {
        for f in FG_FILES {
            assert!(!super::super::choose::SR_FILES.contains(&f), "{f}");
        }
        // The fetcher gets the eight (`scripts/get-nvidia-dlss.ps1`).
        assert_eq!(FG_FILES.len() + super::super::choose::SR_FILES.len(), 8);
    }

    #[test]
    fn the_on_line_names_the_hotkey_and_the_way_out() {
        let line = on_line(2);
        assert!(!line.contains('\n'));
        assert!(
            line.contains("Ctrl+Shift+F5")
                && line.contains("VICTORY_FRAMEGEN=0")
                && line.contains("latency"),
            "{line}"
        );
    }
}

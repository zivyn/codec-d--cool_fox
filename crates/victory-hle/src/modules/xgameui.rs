//! System dialogs a title opens (XGameUi). A profile card has nothing to
//! show and closes at once. Text entry opens a small host dialog (title,
//! description, default text, the console's length limit) on a thread of its own and
//! completes the call with what the user typed, or as cancelled (`E_ABORT`)
//! when the dialog is dismissed or cannot open. `VICTORY_TEXT_ENTRY=default`
//! answers with the title's default text at once (a run nobody sits at, a
//! dialog on a parked window waits for no one) and `=cancel` as cancelled.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::census;
use super::xasync::{self, AsyncBlock, E_ABORT};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};

pub const PROVIDER: Guid = Guid::new(
    0xdfcd_4649,
    0x4ff8,
    0x4043,
    [0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0],
);
/// As the title (2026) asks for it; the slots it calls (0x38,
/// 0x40, 0x88-0x98) take the public API's arguments in the 2020 order.
pub const IID_2026: Guid = Guid::new(
    0xeaf6_69df,
    0x5542,
    0x4590,
    [0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc],
);

pub static OBJECT: Object = Object::new("game ui", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID_2026, &OBJECT)];

type This = *const Object;

static PROFILE: u8 = 0;
static TEXT: u8 = 0;

extern "system" fn profile_card_async(
    _: This,
    block: *mut AsyncBlock,
    _user: *const c_void,
    xuid: u64,
) -> HRESULT {
    census::note("game ui", "profile card");
    tracing::info!(xuid, "profile card: nothing to show");
    xasync::finished(block, (&raw const PROFILE).cast(), S_OK)
}
extern "system" fn profile_card_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const PROFILE).cast(), 0, none, none.cast())
}

static MESSAGE: u8 = 0;
static ERROR_DIALOG: u8 = 0;
static ACHIEVEMENTS: u8 = 0;
static INVITE: u8 = 0;

/// A message dialog (title, text, up to three buttons) is answered with its
/// default button, at once: nobody is shown a dialog on a parked window, and
/// the default is the safe choice a title marks. The text goes to the log.
/// Like every `XGameUi` call, the block comes first.
#[allow(clippy::too_many_arguments)]
extern "system" fn message_dialog_async(
    _: This,
    block: *mut AsyncBlock,
    title: *const c_char,
    content: *const c_char,
    first: *const c_char,
    second: *const c_char,
    third: *const c_char,
    default_button: u32,
    _cancel_button: u32,
) -> HRESULT {
    census::note("game ui", "message dialog");
    let [title, content, first, second, third] =
        [title, content, first, second, third].map(|t| text(t).unwrap_or_default());
    tracing::info!(
        title,
        content,
        first,
        second,
        third,
        default_button,
        "message dialog: answered with the default button"
    );
    xasync::finished_with(
        block,
        (&raw const MESSAGE).cast(),
        Ok(xasync::bytes(default_button)),
    )
}
extern "system" fn message_dialog_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut u32,
) -> HRESULT {
    xasync::result(block, (&raw const MESSAGE).cast(), out)
}

/// An error dialog is shown to nobody: the code and context go to the log.
extern "system" fn error_dialog_async(
    _: This,
    block: *mut AsyncBlock,
    error: HRESULT,
    context: *const c_char,
) -> HRESULT {
    census::note("game ui", "error dialog");
    tracing::info!(
        error = format_args!("{:#010x}", error as u32),
        context = text(context).unwrap_or_default(),
        "error dialog: nothing to show"
    );
    xasync::finished(block, (&raw const ERROR_DIALOG).cast(), S_OK)
}
extern "system" fn error_dialog_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(
        block,
        (&raw const ERROR_DIALOG).cast(),
        0,
        none,
        none.cast(),
    )
}

/// There is no achievements page, as there is no Xbox profile behind the
/// offline user: the call is over as soon as it is made, as when a player
/// closes the page at once.
extern "system" fn achievements_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    census::note("game ui", "achievements page");
    tracing::info!("achievements page: nothing to show");
    xasync::finished(block, (&raw const ACHIEVEMENTS).cast(), S_OK)
}
extern "system" fn achievements_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(
        block,
        (&raw const ACHIEVEMENTS).cast(),
        0,
        none,
        none.cast(),
    )
}

/// Invites go through the service: the page closes at once.
extern "system" fn send_invite_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    census::note("game ui", "send invite page");
    tracing::info!("send invite page: nothing to show");
    xasync::finished(block, (&raw const INVITE).cast(), S_OK)
}
extern "system" fn send_invite_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const INVITE).cast(), 0, none, none.cast())
}

/// Where the system's notifications appear: nothing appears.
extern "system" fn notification_position(_: This, hint: u32) -> HRESULT {
    census::note("game ui", "notification position");
    tracing::debug!(hint, "notification position hint");
    S_OK
}

/// The title treats `E_ABORT` as cancelled and goes on; any
/// other failure as an error.
extern "system" fn text_entry_async(
    _: This,
    block: *mut AsyncBlock,
    title: *const c_char,
    description: *const c_char,
    default: *const c_char,
    scope: u32,
    max_length: u32,
) -> HRESULT {
    let [title, description, default] =
        [title, description, default].map(|t| text(t).unwrap_or_default());
    let max_length = max_length_for(scope, max_length);
    let password = scope == PASSWORD;
    census::note("game ui", "text entry");
    tracing::info!(title, description, max_length, password, "text entry");
    xasync::pending_with(block, (&raw const TEXT).cast(), move || {
        match ask(&title, &description, &default, max_length, password) {
            Some(typed) => {
                tracing::info!(length = typed.chars().count(), "text entry: done");
                let mut bytes = limit(&typed, max_length).into_bytes();
                bytes.push(0);
                Ok(bytes)
            }
            None => {
                tracing::info!("text entry: cancelled");
                Err(E_ABORT)
            }
        }
    })
}
/// Bytes of the result, its NUL included.
extern "system" fn text_entry_size(_: This, block: *mut AsyncBlock, out: *mut u32) -> HRESULT {
    let mut size = 0;
    let hr = xasync::XAsyncGetResultSize(block, &mut size);
    if hr < 0 {
        return hr;
    }
    put(out, size as u32)
}
extern "system" fn text_entry_result(
    _: This,
    block: *mut AsyncBlock,
    size: u32,
    buffer: *mut c_char,
    used: *mut u32,
) -> HRESULT {
    let mut written = 0;
    let identity = (&raw const TEXT).cast();
    let hr = xasync::XAsyncGetResult(block, identity, size as usize, buffer.cast(), &mut written);
    if hr < 0 || used.is_null() {
        return hr;
    }
    put(used, written as u32)
}

/// The console's most characters for a text entry.
const MAX_LENGTH: u32 = 1024;
/// `XGameUiTextEntryInputScope::Password`.
const PASSWORD: u32 = 31;

/// The limit the console applies, as documented: the title's, at most
/// 1024; 1024 for 0 and for a password, whatever the title asks.
fn max_length_for(scope: u32, max: u32) -> u32 {
    if max == 0 || scope == PASSWORD {
        MAX_LENGTH
    } else {
        max.min(MAX_LENGTH)
    }
}

/// At most `max` characters.
fn limit(typed: &str, max: u32) -> String {
    typed.chars().take(max as usize).collect()
}

/// Who answers a text entry.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Answer {
    /// The user, in a host dialog.
    User,
    /// The title's default text, at once.
    Default,
    /// Nobody: cancelled.
    Cancelled,
}

impl Answer {
    /// `VICTORY_TEXT_ENTRY`'s value; anything else asks the user.
    fn parse(value: Option<&str>) -> Answer {
        match value.map(str::trim) {
            Some("default") => Answer::Default,
            Some("cancel") => Answer::Cancelled,
            _ => Answer::User,
        }
    }

    #[cfg(not(test))]
    fn configured() -> Answer {
        static ANSWER: std::sync::LazyLock<Answer> = std::sync::LazyLock::new(|| {
            Answer::parse(std::env::var("VICTORY_TEXT_ENTRY").ok().as_deref())
        });
        *ANSWER
    }

    /// The text for an entry whose default is `default`; `user` runs the
    /// dialog only when the user is the one to answer.
    fn text(self, default: &str, user: impl FnOnce() -> Option<String>) -> Option<String> {
        match self {
            Answer::User => user(),
            Answer::Default => Some(default.to_owned()),
            Answer::Cancelled => None,
        }
    }
}

/// Asks the user in a modal host dialog; `None` if dismissed.
#[cfg(not(test))]
fn ask(title: &str, description: &str, default: &str, max: u32, password: bool) -> Option<String> {
    Answer::configured().text(default, || {
        dialog::ask(title, description, default, max, password)
    })
}

/// Tests answer for the user: "typed" for a title starting with "Type",
/// cancelled otherwise.
#[cfg(test)]
fn ask(title: &str, _: &str, default: &str, _: u32, password: bool) -> Option<String> {
    tests::note_ask(title, password);
    title.starts_with("Type").then(|| format!("{default}typed"))
}

mod dialog {
    use windows_sys::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus;
    use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, DLGTEMPLATE};

    const EDIT: i32 = 100;
    // Edit control messages (the controls headers).
    const EM_SETSEL: u32 = 0xb1;
    const EM_LIMITTEXT: u32 = 0xc5;

    /// The dialog's state, behind its user data while it runs.
    struct Entry {
        max: u32,
        typed: Option<String>,
    }

    pub(super) fn edit_style(password: bool) -> u32 {
        let style = wm::WS_BORDER | wm::WS_TABSTOP | wm::ES_AUTOHSCROLL as u32;
        if password {
            style | wm::ES_PASSWORD as u32
        } else {
            style
        }
    }

    /// The description, an edit box with the default text, OK and Cancel,
    /// from an in-memory template (dialog units, the system font); Enter
    /// accepts, Esc cancels.
    #[allow(dead_code)] // unused in test builds
    pub(super) fn ask(
        title: &str,
        description: &str,
        default: &str,
        max: u32,
        password: bool,
    ) -> Option<String> {
        let mut t: Vec<u16> = Vec::new();
        fn dword(t: &mut Vec<u16>, v: u32) {
            t.extend([v as u16, (v >> 16) as u16]);
        }
        fn text(t: &mut Vec<u16>, s: &str) {
            t.extend(s.encode_utf16().filter(|&c| c != 0));
            t.push(0);
        }
        let style = wm::WS_POPUP | wm::WS_CAPTION | wm::WS_SYSMENU;
        let flags = (wm::DS_MODALFRAME | wm::DS_CENTER | wm::DS_SETFOREGROUND) as u32;
        dword(&mut t, style | flags);
        dword(&mut t, wm::WS_EX_TOPMOST);
        t.extend([4, 0, 0, 240, 62, 0, 0]); // items, x, y, cx, cy, no menu, default class
        text(&mut t, title);
        let mut item = |style: u32, rect: [u16; 4], id: u16, class: u16, caption: &str| {
            if t.len() % 2 == 1 {
                t.push(0); // items start on a DWORD
            }
            dword(&mut t, wm::WS_CHILD | wm::WS_VISIBLE | style);
            dword(&mut t, 0);
            t.extend(rect);
            t.extend([id, 0xffff, class]);
            text(&mut t, caption);
            t.push(0); // no creation data
        };
        let (button, edit, label) = (0x80, 0x81, 0x82);
        let tab = wm::WS_TABSTOP;
        item(0, [7, 7, 226, 10], 0xffff, label, description);
        item(
            edit_style(password),
            [7, 20, 226, 12],
            EDIT as u16,
            edit,
            default,
        );
        let ok = wm::BS_DEFPUSHBUTTON as u32 | tab;
        item(ok, [129, 40, 50, 14], wm::IDOK as u16, button, "OK");
        let cancel = wm::BS_PUSHBUTTON as u32 | tab;
        item(
            cancel,
            [183, 40, 50, 14],
            wm::IDCANCEL as u16,
            button,
            "Cancel",
        );
        // The template must start on a DWORD.
        let template: Vec<u32> = t
            .chunks(2)
            .map(|c| u32::from(c[0]) | u32::from(c.get(1).copied().unwrap_or(0)) << 16)
            .collect();
        let mut entry = Entry { max, typed: None };
        // SAFETY: a complete template and our dialog procedure; `entry`
        // outlives the modal dialog.
        unsafe {
            wm::DialogBoxIndirectParamW(
                GetModuleHandleW(std::ptr::null()),
                template.as_ptr().cast::<DLGTEMPLATE>(),
                std::ptr::null_mut(),
                Some(procedure),
                (&raw mut entry) as LPARAM,
            );
        }
        entry.typed
    }

    extern "system" fn procedure(
        dialog: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> isize {
        // SAFETY: our dialog; its user data is the `Entry` from `ask`,
        // stored at WM_INITDIALOG.
        unsafe {
            let edit = wm::GetDlgItem(dialog, EDIT);
            match message {
                wm::WM_INITDIALOG => {
                    wm::SetWindowLongPtrW(dialog, wm::GWLP_USERDATA, lparam);
                    let entry = &*(lparam as *const Entry);
                    wm::SendMessageW(edit, EM_LIMITTEXT, entry.max as WPARAM, 0);
                    wm::SendMessageW(edit, EM_SETSEL, 0, -1);
                    SetFocus(edit);
                    0 // focus set here
                }
                wm::WM_COMMAND => {
                    let user_data = wm::GetWindowLongPtrW(dialog, wm::GWLP_USERDATA);
                    if user_data == 0 {
                        return 0;
                    }
                    let entry = &mut *(user_data as *mut Entry);
                    match (wparam & 0xffff) as i32 {
                        wm::IDOK => {
                            let mut buffer =
                                vec![0u16; wm::GetWindowTextLengthW(edit) as usize + 1];
                            let n =
                                wm::GetWindowTextW(edit, buffer.as_mut_ptr(), buffer.len() as i32);
                            entry.typed =
                                Some(String::from_utf16_lossy(&buffer[..n.max(0) as usize]));
                            wm::EndDialog(dialog, 1);
                        }
                        wm::IDCANCEL => {
                            wm::EndDialog(dialog, 0);
                        }
                        _ => return 0,
                    }
                    1
                }
                _ => 0,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn command_before_init_is_ignored() {
            assert_eq!(
                procedure(std::ptr::null_mut(), wm::WM_COMMAND, wm::IDOK as WPARAM, 0,),
                0
            );
        }
    }
}

static VTABLE: Methods<20> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    message_dialog_async as *const (),  // 0x18
    message_dialog_result as *const (), // 0x20
    send_invite_async as *const (),     // 0x28
    send_invite_result as *const (),    // 0x30
    profile_card_async as *const (),    // 0x38
    profile_card_result as *const (),   // 0x40
    achievements_async as *const (),    // 0x48
    achievements_result as *const (),   // 0x50
    missing::<11> as *const (),         // 0x58 player picker
    missing::<12> as *const (),         // 0x60
    missing::<13> as *const (),         // 0x68
    error_dialog_async as *const (),    // 0x70
    error_dialog_result as *const (),   // 0x78
    notification_position as *const (), // 0x80
    text_entry_async as *const (),      // 0x88
    text_entry_size as *const (),       // 0x90
    text_entry_result as *const (),     // 0x98
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    /// Who answers follows `VICTORY_TEXT_ENTRY`: the user unless told
    /// otherwise, and then the dialog is not opened at all.
    #[test]
    fn text_entry_can_answer_with_the_default_or_cancel() {
        assert_eq!(Answer::parse(None), Answer::User);
        assert_eq!(Answer::parse(Some("")), Answer::User);
        assert_eq!(Answer::parse(Some("ask")), Answer::User);
        assert_eq!(Answer::parse(Some(" default ")), Answer::Default);
        assert_eq!(Answer::parse(Some("cancel")), Answer::Cancelled);
        let dialog = || Some("typed".to_owned());
        let never = || -> Option<String> { panic!("a dialog opened with nobody to answer it") };
        assert_eq!(Answer::User.text("abc", dialog).as_deref(), Some("typed"));
        assert_eq!(Answer::User.text("abc", || None), None);
        assert_eq!(Answer::Default.text("abc", never).as_deref(), Some("abc"));
        assert_eq!(Answer::Default.text("", never).as_deref(), Some(""));
        assert_eq!(Answer::Cancelled.text("abc", never), None);
    }

    #[test]
    fn dialogs_end_with_what_was_typed() {
        let this: This = &OBJECT;
        let mut b = block();
        type Card = extern "system" fn(This, *mut AsyncBlock, *const c_void, u64) -> HRESULT;
        type Done = extern "system" fn(This, *mut AsyncBlock) -> HRESULT;
        assert_eq!(
            method::<Card>(&OBJECT, 0x38)(this, &mut b, std::ptr::null(), 1),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(method::<Done>(&OBJECT, 0x40)(this, &mut b), S_OK);

        type Entry = extern "system" fn(
            This,
            *mut AsyncBlock,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> HRESULT;
        type Size = extern "system" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
        type Result_ =
            extern "system" fn(This, *mut AsyncBlock, u32, *mut c_char, *mut u32) -> HRESULT;
        let null = std::ptr::null();
        let entry = method::<Entry>(&OBJECT, 0x88);
        // Dismissed: cancelled.
        let mut b = block();
        assert_eq!(
            entry(this, &mut b, c"Name".as_ptr(), null, null, 0, 16),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), E_ABORT);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size),
            E_ABORT
        );
        // Typed: the text, cut to the limit, with its NUL.
        let mut b = block();
        let default = c"abc".as_ptr();
        assert_eq!(
            entry(this, &mut b, c"Type".as_ptr(), null, default, 0, 6),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size), S_OK);
        assert_eq!(size, 7);
        let mut out = [0 as c_char; 7];
        let mut used = 0;
        let result = method::<Result_>(&OBJECT, 0x98);
        assert_eq!(result(this, &mut b, 7, out.as_mut_ptr(), &mut used), S_OK);
        assert_eq!((text(out.as_ptr()).as_deref(), used), (Some("abctyp"), 7));
        assert_eq!(limit("\u{e9}t\u{e9}s", 3), "\u{e9}t\u{e9}");
    }

    /// 0 and limits over 1024 mean 1024; a password ignores the title's.
    #[test]
    fn text_entry_limits_follow_the_console() {
        assert_eq!(max_length_for(0, 0), 1024);
        assert_eq!(max_length_for(0, 5000), 1024);
        assert_eq!(max_length_for(0, 16), 16);
        assert_eq!(max_length_for(PASSWORD, 8), 1024);

        type Entry = extern "system" fn(
            This,
            *mut AsyncBlock,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> HRESULT;
        type Size = extern "system" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
        type Result_ =
            extern "system" fn(This, *mut AsyncBlock, u32, *mut c_char, *mut u32) -> HRESULT;
        let this: This = &OBJECT;
        let entry = method::<Entry>(&OBJECT, 0x88);
        let null = std::ptr::null();
        let long = std::ffi::CString::new("a".repeat(2000)).unwrap();
        for (scope, max, default, expect) in [
            (0, 0, long.as_ptr(), 1025),
            (PASSWORD, 8, c"abc".as_ptr(), 9),
        ] {
            let mut b = block();
            let title = c"Type".as_ptr();
            assert_eq!(entry(this, &mut b, title, null, default, scope, max), S_OK);
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
            let mut size = 0;
            assert_eq!(method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size), S_OK);
            assert_eq!(size, expect, "scope {scope}, max {max}");
            let mut out = vec![0 as c_char; size as usize];
            let result = method::<Result_>(&OBJECT, 0x98);
            let used = std::ptr::null_mut();
            assert_eq!(result(this, &mut b, size, out.as_mut_ptr(), used), S_OK);
        }
    }

    static ASKED: std::sync::Mutex<Vec<(String, bool)>> = std::sync::Mutex::new(Vec::new());

    pub(super) fn note_ask(title: &str, password: bool) {
        ASKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((title.to_owned(), password));
    }

    fn asked_password(title: &str) -> Option<bool> {
        ASKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rev()
            .find(|(t, _)| t == title)
            .map(|(_, p)| *p)
    }

    #[test]
    fn password_scope_masks_the_edit_control() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        let plain = dialog::edit_style(false);
        assert_eq!(
            plain,
            wm::WS_BORDER | wm::WS_TABSTOP | wm::ES_AUTOHSCROLL as u32
        );
        assert_eq!(plain & (wm::ES_PASSWORD as u32), 0);
        assert_eq!(dialog::edit_style(true), plain | (wm::ES_PASSWORD as u32));

        type Entry = extern "system" fn(
            This,
            *mut AsyncBlock,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> HRESULT;
        let this: This = &OBJECT;
        let entry = method::<Entry>(&OBJECT, 0x88);
        let null = std::ptr::null();

        for (title, scope, expect_password) in [
            (c"TypePlainScope", 0u32, false),
            (c"TypeUrlScope", 1u32, false),
            (c"TypePasswordScope", PASSWORD, true),
        ] {
            let mut b = block();
            assert_eq!(
                entry(this, &mut b, title.as_ptr(), null, null, scope, 16),
                S_OK
            );
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
            assert_eq!(
                asked_password(title.to_str().unwrap()),
                Some(expect_password),
                "scope {scope}"
            );
        }
    }

    /// The page calls the title may make complete at once, with the result
    /// each is documented to have.
    #[test]
    fn dialogs_without_a_screen_complete_on_their_own() {
        type Message = extern "system" fn(
            This,
            *mut AsyncBlock,
            *const c_char,
            *const c_char,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> HRESULT;
        type MessageResult = extern "system" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
        type Error = extern "system" fn(This, *mut AsyncBlock, HRESULT, *const c_char) -> HRESULT;
        type Page = extern "system" fn(This, *mut AsyncBlock) -> HRESULT;
        let this: This = &OBJECT;

        let mut b = block();
        let none = std::ptr::null();
        let begin = method::<Message>(&OBJECT, 0x18);
        let hr = begin(
            this,
            &mut b,
            c"Save".as_ptr(),
            c"Retry?".as_ptr(),
            c"Yes".as_ptr(),
            c"No".as_ptr(),
            none,
            1,
            1,
        );
        assert_eq!(hr, S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut button = 9;
        assert_eq!(
            method::<MessageResult>(&OBJECT, 0x20)(this, &mut b, &mut button),
            S_OK
        );
        assert_eq!(button, 1, "the default button");

        let mut b = block();
        let error = method::<Error>(&OBJECT, 0x70);
        assert_eq!(
            error(this, &mut b, 0x8007_0005_u32 as i32, c"loading".as_ptr()),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(method::<Page>(&OBJECT, 0x78)(this, &mut b), S_OK);

        for (begin, done) in [(0x28, 0x30), (0x48, 0x50)] {
            let mut b = block();
            assert_eq!(method::<Page>(&OBJECT, begin)(this, &mut b), S_OK);
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
            assert_eq!(method::<Page>(&OBJECT, done)(this, &mut b), S_OK);
        }

        type Position = extern "system" fn(This, u32) -> HRESULT;
        assert_eq!(method::<Position>(&OBJECT, 0x80)(this, 3), S_OK);
        assert!(census::count("game ui", "message dialog") >= 1);
    }
}

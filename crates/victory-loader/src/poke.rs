//! Writes byte strings into the loaded image (`VICTORY_POKE`, diagnostics).
//!
//! The list is `<rva>:<value>,...` (hex). A value of one or two digits is a
//! single byte; an even number of digits above two is a byte string written
//! in the order given. `<rva>:expect=<hex>:write=<hex>` writes only where the
//! memory holds `expect` now (the same length as `write`), so a list made for
//! another build of the title leaves it alone. Entries without `expect` are
//! written again every 500 ms (the title rewrites some data); entries with
//! `expect` are written once. `:once` and `:repeat` override either default.
//!
//! The first pass runs in the caller's thread, so it is done before the
//! title's main thread starts. Pages that are not writable are made so for
//! the copy and put back after it (code pages are flushed from the
//! instruction cache). Every entry is logged: applied, or skipped and why.
//! With `all_or_nothing`, one entry that cannot be written writes none (and
//! undoes the ones already written).

/// One parsed entry of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Offset from the image base.
    pub rva: usize,
    /// The bytes to write.
    pub write: Vec<u8>,
    /// The bytes the memory must hold for the write to happen.
    pub expect: Option<Vec<u8>>,
    /// Whether the write is repeated every 500 ms after the first pass.
    pub repeat: bool,
}

fn hex_number(s: &str) -> Option<usize> {
    usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
}

/// `s` as bytes: one or two digits are one byte, more must be an even number.
fn hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    let digits = s.trim();
    let digits = digits.strip_prefix("0x").unwrap_or(digits);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("`{s}` is not hex"));
    }
    if digits.len() <= 2 {
        return Ok(vec![
            u8::from_str_radix(digits, 16).map_err(|e| e.to_string())?,
        ]);
    }
    if digits.len() % 2 != 0 {
        return Err(format!("`{s}` has an odd number of digits"));
    }
    Ok(digits
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).unwrap_or(0);
            let lo = (pair[1] as char).to_digit(16).unwrap_or(0);
            (hi * 16 + lo) as u8
        })
        .collect())
}

fn parse_entry(item: &str) -> Result<Entry, String> {
    let mut parts = item.split(':');
    let rva = parts
        .next()
        .and_then(hex_number)
        .ok_or("the rva is not hex")?;
    let (mut write, mut expect, mut repeat) = (None, None, None);
    for part in parts {
        let part = part.trim();
        if part.eq_ignore_ascii_case("once") {
            repeat = Some(false);
        } else if part.eq_ignore_ascii_case("repeat") {
            repeat = Some(true);
        } else if let Some(value) = part.strip_prefix("expect=") {
            if expect.replace(hex_bytes(value)?).is_some() {
                return Err("expect is given twice".into());
            }
        } else if part.contains('=') && !part.starts_with("write=") {
            return Err(format!("`{part}` is not understood here"));
        } else if write
            .replace(hex_bytes(part.strip_prefix("write=").unwrap_or(part))?)
            .is_some()
        {
            return Err("the value is given twice".into());
        }
    }
    let write = write.ok_or("there is no value to write")?;
    if expect.as_ref().is_some_and(|e| e.len() != write.len()) {
        return Err("expect and write differ in length".into());
    }
    Ok(Entry {
        rva,
        repeat: repeat.unwrap_or(expect.is_none()),
        write,
        expect,
    })
}

/// The entries of `list`, in order; a malformed one is an error saying why.
/// Empty items (a trailing comma) are not entries.
pub fn parse(list: &str) -> Vec<Result<Entry, String>> {
    list.split(',')
        .filter(|item| !item.trim().is_empty())
        .map(parse_entry)
        .collect()
}

#[cfg(windows)]
fn show(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    for b in bytes.iter().take(16) {
        let _ = write!(text, "{b:02x}");
    }
    if bytes.len() > 16 {
        text.push_str("..");
    }
    text
}

/// What one write did.
#[cfg(windows)]
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    /// Written; the bytes that were there.
    Applied(Vec<u8>),
    /// The memory already held the bytes.
    Unchanged,
    /// Left alone, and why.
    Skipped(String),
}

#[cfg(windows)]
unsafe fn read(at: usize, n: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = vec![0u8; n];
    let mut got = 0usize;
    // SAFETY: a buffer of `n` bytes; an unreadable range makes the call fail.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            bytes.as_mut_ptr().cast(),
            n,
            &mut got,
        )
    };
    (ok != 0 && got == n).then_some(bytes)
}

/// Copies `bytes` to `at`, making each page that is not writable writable for
/// the copy and restoring its protection after. The error is a Win32 code.
#[cfg(windows)]
unsafe fn write_through(at: usize, bytes: &[u8]) -> Result<(), u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_READWRITE, PAGE_WRITECOPY,
        VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const ERROR_INVALID_ADDRESS: u32 = 487;
    let end = at + bytes.len();
    let mut cur = at;
    let mut changed: Vec<(usize, usize, u32)> = Vec::new();
    let mut failed = None;
    while cur < end {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(cur as *const _, &mut m, size_of_val(&m)) } == 0 {
            // SAFETY: no arguments.
            failed = Some(unsafe { GetLastError() });
            break;
        }
        if m.State != MEM_COMMIT {
            failed = Some(ERROR_INVALID_ADDRESS);
            break;
        }
        let n = (m.BaseAddress as usize + m.RegionSize).min(end) - cur;
        let writable =
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
        if m.Protect & writable == 0 {
            let code = PAGE_EXECUTE | PAGE_EXECUTE_READ;
            let want = if m.Protect & code != 0 {
                PAGE_EXECUTE_READWRITE
            } else {
                PAGE_READWRITE
            };
            let mut old = 0u32;
            // SAFETY: committed pages of this process, put back below.
            if unsafe { VirtualProtect(cur as *const _, n, want, &mut old) } == 0 {
                // SAFETY: no arguments.
                failed = Some(unsafe { GetLastError() });
                break;
            }
            changed.push((cur, n, old));
        }
        cur += n;
    }
    if failed.is_none() {
        // SAFETY: every page of the range is writable now.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
        }
    }
    for &(page, n, old) in changed.iter().rev() {
        let mut ignored = 0u32;
        // SAFETY: the pages changed above.
        unsafe { VirtualProtect(page as *const _, n, old, &mut ignored) };
    }
    failed.map_or(Ok(()), Err)
}

/// Writes `write` at `base + rva`; with `checked`, only when the memory holds
/// `expect` (if the entry has one). Not written when the bytes are there already.
#[cfg(windows)]
unsafe fn patch(base: usize, size: usize, entry: &Entry, checked: bool) -> Outcome {
    let n = entry.write.len();
    if entry.rva.checked_add(n).is_none_or(|end| end > size) {
        return Outcome::Skipped("outside the image".into());
    }
    let at = base + entry.rva;
    // SAFETY: the range is inside the image; the read fails cleanly if not mapped.
    let Some(now) = (unsafe { read(at, n) }) else {
        return Outcome::Skipped("the memory cannot be read".into());
    };
    if checked
        && let Some(expect) = &entry.expect
        && now != *expect
    {
        return Outcome::Skipped(format!("expected bytes differ (found {})", show(&now)));
    }
    if now == entry.write {
        return Outcome::Unchanged;
    }
    // SAFETY: inside the image, made writable for the copy only.
    match unsafe { write_through(at, &entry.write) } {
        Ok(()) => Outcome::Applied(now),
        Err(code) => Outcome::Skipped(format!("protection failed (error {code})")),
    }
}

/// The first pass over `list`, logging one line per entry through `log`.
/// Returns the entries that were written (or already held their bytes), or
/// `None` when `all_or_nothing` found a problem and wrote nothing.
///
/// # Safety
/// `base..base + size` is the mapped image (or other memory of the process
/// that may be written), and what the entries change may be changed.
#[cfg(windows)]
pub unsafe fn first_pass(
    base: usize,
    size: usize,
    list: &str,
    all_or_nothing: bool,
    log: &mut dyn FnMut(String),
) -> Option<Vec<Entry>> {
    let parsed = parse(list);
    let mut entries = Vec::new();
    let mut bad = false;
    for (i, item) in parsed.into_iter().enumerate() {
        match item {
            Ok(entry) => entries.push(entry),
            Err(why) => {
                bad = true;
                log(format!("VIctory: poke entry {}: skipped ({why})", i + 1));
            }
        }
    }
    if all_or_nothing {
        // Check everything before writing anything.
        for entry in &entries {
            let n = entry.write.len();
            let problem = if entry.rva.checked_add(n).is_none_or(|end| end > size) {
                Some("outside the image".to_owned())
            } else if let Some(expect) = &entry.expect {
                // SAFETY: inside the image.
                match unsafe { read(base + entry.rva, n) } {
                    None => Some("the memory cannot be read".to_owned()),
                    Some(now) if now != *expect => {
                        Some(format!("expected bytes differ (found {})", show(&now)))
                    }
                    Some(_) => None,
                }
            } else {
                None
            };
            if let Some(why) = problem {
                bad = true;
                log(format!(
                    "VIctory: poke title+{:#x}: skipped ({why})",
                    entry.rva
                ));
            }
        }
        if bad {
            log("VIctory: poke: all-or-nothing, nothing written".into());
            return None;
        }
    }
    let mut written: Vec<(&Entry, Vec<u8>)> = Vec::new();
    let mut live = Vec::new();
    for entry in &entries {
        // SAFETY: as the caller promised.
        match unsafe { patch(base, size, entry, true) } {
            Outcome::Applied(was) => {
                log(format!(
                    "VIctory: poke title+{:#x}: applied, {} bytes, was {} now {}",
                    entry.rva,
                    entry.write.len(),
                    show(&was),
                    show(&entry.write)
                ));
                written.push((entry, was));
                live.push(entry.clone());
            }
            Outcome::Unchanged => {
                log(format!(
                    "VIctory: poke title+{:#x}: applied, {} bytes, already {}",
                    entry.rva,
                    entry.write.len(),
                    show(&entry.write)
                ));
                live.push(entry.clone());
            }
            Outcome::Skipped(why) => {
                log(format!(
                    "VIctory: poke title+{:#x}: skipped ({why})",
                    entry.rva
                ));
                if all_or_nothing {
                    // Undo what was written, last first.
                    for (done, was) in written.iter().rev() {
                        let undo = Entry {
                            write: was.clone(),
                            expect: None,
                            ..(*done).clone()
                        };
                        // SAFETY: the bytes this pass just wrote.
                        unsafe { patch(base, size, &undo, false) };
                        log(format!("VIctory: poke title+{:#x}: undone", done.rva));
                    }
                    log("VIctory: poke: all-or-nothing, nothing written".into());
                    return None;
                }
            }
        }
    }
    Some(live)
}

/// Writes the entries that repeat again, where the memory has changed.
///
/// # Safety
/// As [`first_pass`].
#[cfg(windows)]
pub unsafe fn repeat_pass(base: usize, size: usize, entries: &[Entry]) {
    for entry in entries.iter().filter(|e| e.repeat) {
        // SAFETY: as the caller promised.
        unsafe { patch(base, size, entry, false) };
    }
}

/// Starts the poke from the process's environment: `VICTORY_POKE` is the
/// list, `VICTORY_POKE_ALL=1` makes it all-or-nothing, `VICTORY_POKE_AFTER`
/// is seconds to wait before the first write (the first pass is then in a
/// thread of its own, otherwise it is done when this returns). Entries that
/// repeat keep being written twice a second.
///
/// # Safety
/// `base..base + size` is the mapped image.
#[cfg(windows)]
pub unsafe fn start(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_POKE") else {
        return;
    };
    let all = std::env::var("VICTORY_POKE_ALL").is_ok_and(|v| v == "1");
    let after = std::env::var("VICTORY_POKE_AFTER")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.0)
        .map_or(std::time::Duration::ZERO, |s| {
            std::time::Duration::from_secs_f64(s.min(3600.0))
        });
    let run = move || {
        let mut log = |line: String| eprintln!("{line}");
        // SAFETY: the image stays mapped for the run.
        unsafe { first_pass(base, size, &list, all, &mut log) }
    };
    let repeat = move |entries: Vec<Entry>| {
        if entries.iter().any(|e| e.repeat) {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                // SAFETY: the image stays mapped for the run.
                unsafe { repeat_pass(base, size, &entries) };
            }
        }
    };
    if after.is_zero() {
        if let Some(entries) = run() {
            std::thread::spawn(move || repeat(entries));
        }
    } else {
        std::thread::spawn(move || {
            std::thread::sleep(after);
            if let Some(entries) = run() {
                repeat(entries);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(rva: usize, write: &[u8], expect: Option<&[u8]>, repeat: bool) -> Entry {
        Entry {
            rva,
            write: write.to_vec(),
            expect: expect.map(<[u8]>::to_vec),
            repeat,
        }
    }

    #[test]
    fn old_syntax_is_a_repeating_single_byte() {
        let list = parse("10:5, 0x20:0xff,30:00,");
        assert_eq!(
            list,
            [
                Ok(entry(0x10, &[5], None, true)),
                Ok(entry(0x20, &[0xff], None, true)),
                Ok(entry(0x30, &[0], None, true)),
            ]
        );
    }

    #[test]
    fn old_syntax_still_drops_malformed_entries() {
        let list = parse("zz:1,10,10:1ff,11:g1,12:123");
        assert_eq!(list.len(), 5);
        assert!(list.iter().all(Result::is_err));
    }

    #[test]
    fn byte_strings_are_written_in_the_order_given() {
        assert_eq!(
            parse("40:0a0b0c")[0],
            Ok(entry(0x40, &[0x0a, 0x0b, 0x0c], None, true))
        );
        assert_eq!(
            parse("40:write=0102:once")[0],
            Ok(entry(0x40, &[1, 2], None, false))
        );
    }

    #[test]
    fn expect_and_write_in_either_order_run_once() {
        let want = Ok(entry(0x50, &[7, 8], Some(&[1, 2]), false));
        assert_eq!(parse("50:expect=0102:write=0708")[0], want);
        assert_eq!(parse("50:write=0708:expect=0102")[0], want);
        assert_eq!(
            parse("50:expect=0102:write=0708:repeat")[0],
            Ok(entry(0x50, &[7, 8], Some(&[1, 2]), true))
        );
    }

    #[test]
    fn expect_must_match_the_length_and_a_write_is_needed() {
        assert!(parse("50:expect=01:write=0708")[0].is_err());
        assert!(parse("50:expect=01")[0].is_err());
        assert!(parse("50:once")[0].is_err());
        assert!(parse("50:write=01:write=02")[0].is_err());
        assert!(parse("50:what=01")[0].is_err());
    }

    #[cfg(windows)]
    mod memory {
        use super::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
        };

        const PAGE: usize = 4096;

        /// Two pages made here: the first committed with `protect` and the
        /// bytes 0, 1, 2, ..., the second only reserved.
        struct Buffer(usize);

        impl Buffer {
            fn new(protect: u32) -> Self {
                // SAFETY: a fresh reservation of our own.
                let at =
                    unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }
                        as usize;
                assert_ne!(at, 0);
                // SAFETY: the first page of the reservation.
                let page = unsafe { VirtualAlloc(at as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) }
                    as usize;
                assert_eq!(page, at);
                for i in 0..PAGE {
                    // SAFETY: inside the committed page.
                    unsafe { ((at + i) as *mut u8).write(i as u8) };
                }
                let mut old = 0;
                // SAFETY: the page just committed.
                let ok = unsafe {
                    windows_sys::Win32::System::Memory::VirtualProtect(
                        at as *const _,
                        PAGE,
                        protect,
                        &mut old,
                    )
                };
                assert_ne!(ok, 0);
                Buffer(at)
            }

            fn get(&self, rva: usize, n: usize) -> Vec<u8> {
                // SAFETY: inside the committed page, readable in every protection used here.
                unsafe { read(self.0 + rva, n) }.unwrap()
            }

            fn protection(&self) -> u32 {
                // SAFETY: plain data filled in by the query.
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                unsafe { VirtualQuery(self.0 as *const _, &mut m, size_of_val(&m)) };
                m.Protect
            }

            fn run(&self, list: &str, all: bool) -> (Option<Vec<Entry>>, Vec<String>) {
                let mut lines = Vec::new();
                // SAFETY: the buffer is ours, two pages.
                let done =
                    unsafe { first_pass(self.0, 2 * PAGE, list, all, &mut |l| lines.push(l)) };
                (done, lines)
            }
        }

        impl Drop for Buffer {
            fn drop(&mut self) {
                // SAFETY: the reservation made in `new`.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }

        #[test]
        fn a_write_into_a_read_execute_page_goes_through_and_restores_it() {
            let buf = Buffer::new(PAGE_EXECUTE_READ);
            let (done, lines) = buf.run("10:0xaa,20:write=c0ffee", false);
            assert_eq!(done.unwrap().len(), 2);
            assert_eq!(buf.get(0x10, 1), [0xaa]);
            assert_eq!(buf.get(0x20, 3), [0xc0, 0xff, 0xee]);
            assert_eq!(buf.get(0x11, 1), [0x11]);
            assert_eq!(buf.protection(), PAGE_EXECUTE_READ);
            assert_eq!(lines.len(), 2);
            assert!(lines.iter().all(|l| l.contains("applied")), "{lines:?}");
            assert!(
                lines[0].contains("title+0x10") && lines[0].contains("was 10 now aa"),
                "{lines:?}"
            );
        }

        #[test]
        fn expected_bytes_that_differ_skip_the_entry() {
            let buf = Buffer::new(PAGE_EXECUTE_READ);
            let (done, lines) =
                buf.run("10:expect=1011:write=ffee,20:expect=2021:write=0102", false);
            assert_eq!(done.unwrap().len(), 2);
            assert_eq!(buf.get(0x10, 2), [0xff, 0xee]);
            assert!(lines[0].contains("applied"), "{lines:?}");
            let (_, lines) = buf.run("30:expect=aabb:write=0102", false);
            assert_eq!(buf.get(0x30, 2), [0x30, 0x31]);
            assert!(
                lines[0].contains("skipped") && lines[0].contains("expected bytes differ"),
                "{lines:?}"
            );
            // An entry with expect is written once: a second pass sees its own bytes.
            let (_, lines) = buf.run("10:expect=1011:write=ffee", false);
            assert!(lines[0].contains("skipped"), "{lines:?}");
        }

        #[test]
        fn all_or_nothing_writes_nothing_when_one_entry_differs() {
            let buf = Buffer::new(PAGE_EXECUTE_READ);
            let list = "10:expect=1011:write=ffee,20:expect=0000:write=0102,30:77";
            let (done, lines) = buf.run(list, true);
            assert!(done.is_none());
            assert_eq!(buf.get(0x10, 2), [0x10, 0x11]);
            assert_eq!(buf.get(0x30, 1), [0x30]);
            assert!(
                lines.last().unwrap().contains("nothing written"),
                "{lines:?}"
            );
            // The same list without the flag writes the entries that match.
            let (done, _) = buf.run(list, false);
            assert_eq!(done.unwrap().len(), 2);
            assert_eq!(buf.get(0x10, 2), [0xff, 0xee]);
            assert_eq!(buf.get(0x20, 2), [0x20, 0x21]);
            assert_eq!(buf.get(0x30, 1), [0x77]);
        }

        #[test]
        fn all_or_nothing_refuses_a_malformed_entry() {
            let buf = Buffer::new(PAGE_EXECUTE_READ);
            let (done, _) = buf.run("10:ee,zz:1", true);
            assert!(done.is_none());
            assert_eq!(buf.get(0x10, 1), [0x10]);
        }

        #[test]
        fn all_or_nothing_undoes_the_writes_before_one_that_fails() {
            let buf = Buffer::new(PAGE_EXECUTE_READ);
            // The last entry reaches into the page that is only reserved.
            let list = format!("10:ee,20:0102,{:x}:aabbccdd", PAGE - 2);
            let (done, lines) = buf.run(&list, true);
            assert!(done.is_none(), "{lines:?}");
            assert_eq!(buf.get(0x10, 1), [0x10]);
            assert_eq!(buf.get(0x20, 2), [0x20, 0x21]);
            assert_eq!(buf.protection(), PAGE_EXECUTE_READ);
            assert!(lines.iter().any(|l| l.contains("undone")), "{lines:?}");
            // Without the flag the other entries stay written.
            let (done, _) = buf.run(&list, false);
            assert_eq!(done.unwrap().len(), 2);
            assert_eq!(buf.get(0x10, 1), [0xee]);
        }

        #[test]
        fn an_entry_outside_the_image_is_skipped_and_logged() {
            let buf = Buffer::new(PAGE_READWRITE);
            let (done, lines) = buf.run(&format!("{:x}:01,10:09", 2 * PAGE), false);
            assert_eq!(done.unwrap().len(), 1);
            assert!(lines[0].contains("outside the image"), "{lines:?}");
            assert_eq!(buf.get(0x10, 1), [9]);
        }

        #[test]
        fn repeating_entries_are_written_again_and_once_entries_are_not() {
            let buf = Buffer::new(PAGE_READWRITE);
            let (done, _) = buf.run("10:aa,20:once:bb", false);
            let entries = done.unwrap();
            // SAFETY: the page is writable, and ours.
            unsafe {
                ((buf.0 + 0x10) as *mut u8).write(0);
                ((buf.0 + 0x20) as *mut u8).write(0);
                repeat_pass(buf.0, 2 * PAGE, &entries);
            }
            assert_eq!(buf.get(0x10, 1), [0xaa]);
            assert_eq!(buf.get(0x20, 1), [0]);
            assert_eq!(buf.protection(), PAGE_READWRITE);
        }
    }
}

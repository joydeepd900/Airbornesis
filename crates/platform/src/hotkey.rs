use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use crate::error::PlatformError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotkeyStatus {
    Active(String),
    WaylandCompositorManaged,
    Unsupported,
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeySpec {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
    pub meta: bool,
    pub key_code: u32,
}

/// Parses hotkey strings like `"Ctrl+Shift+Alt+A"` into modifiers and an ASCII/VK code.
pub fn parse_hotkey_spec(spec: &str) -> Result<HotkeySpec, PlatformError> {
    let mut out = HotkeySpec {
        ctrl: false,
        shift: false,
        alt: false,
        meta: false,
        key_code: 0,
    };

    for raw_part in spec.split('+') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => out.ctrl = true,
            "shift" => out.shift = true,
            "alt" => out.alt = true,
            "win" | "super" | "meta" => out.meta = true,
            single if single.len() == 1 => {
                let ch = single.bytes().next().unwrap_or(b'A').to_ascii_uppercase();
                if ch.is_ascii_alphanumeric() {
                    out.key_code = u32::from(ch);
                } else {
                    return Err(PlatformError::InputInit(format!(
                        "unsupported hotkey character '{part}'"
                    )));
                }
            }
            other => {
                if let Some(num_str) = other.strip_prefix('f')
                    && let Ok(n) = num_str.parse::<u32>()
                    && (1..=12).contains(&n)
                {
                    out.key_code = 0x70 + (n - 1);
                } else {
                    return Err(PlatformError::InputInit(format!(
                        "unsupported hotkey token '{part}'"
                    )));
                }
            }
        }
    }

    if out.key_code == 0 {
        return Err(PlatformError::InputInit(format!(
            "hotkey '{spec}' must include a primary key"
        )));
    }
    Ok(out)
}

pub struct GlobalHotkeyGuard {
    status: HotkeyStatus,
    stop_flag: Arc<AtomicBool>,
    #[cfg(target_os = "windows")]
    thread_id: Option<u32>,
    thread: Option<JoinHandle<()>>,
}

impl GlobalHotkeyGuard {
    pub fn start(hotkey_spec: &str, on_trigger: impl Fn() + Send + Sync + 'static) -> Self {
        let parsed = match parse_hotkey_spec(hotkey_spec) {
            Ok(p) => p,
            Err(err) => {
                return Self {
                    status: HotkeyStatus::Failed(err.to_string()),
                    stop_flag: Arc::new(AtomicBool::new(true)),
                    #[cfg(target_os = "windows")]
                    thread_id: None,
                    thread: None,
                };
            }
        };

        #[cfg(target_os = "windows")]
        {
            start_windows_hotkey(hotkey_spec, parsed, Arc::new(on_trigger))
        }

        #[cfg(target_os = "linux")]
        {
            let _ = (parsed, on_trigger);
            let status = if std::env::var_os("WAYLAND_DISPLAY").is_some() {
                HotkeyStatus::WaylandCompositorManaged
            } else {
                HotkeyStatus::Unsupported
            };
            Self {
                status,
                stop_flag: Arc::new(AtomicBool::new(true)),
                thread: None,
            }
        }

        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (parsed, on_trigger);
            Self {
                status: HotkeyStatus::Unsupported,
                stop_flag: Arc::new(AtomicBool::new(true)),
                thread: None,
            }
        }
    }

    #[must_use]
    pub fn status(&self) -> &HotkeyStatus {
        &self.status
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        #[cfg(target_os = "windows")]
        if let Some(tid) = self.thread_id.take() {
            use windows::Win32::Foundation::{LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::{PostThreadMessageW, WM_QUIT};
            // SAFETY: `tid` is the valid Win32 thread ID of our still-alive hotkey message loop
            // thread, and `WM_QUIT` safely terminates its `GetMessageW` loop.
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for GlobalHotkeyGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(target_os = "windows")]
fn start_windows_hotkey(
    hotkey_spec: &str,
    parsed: HotkeySpec,
    on_trigger: Arc<dyn Fn() + Send + Sync>,
) -> GlobalHotkeyGuard {
    use std::sync::mpsc;
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, RegisterHotKey,
        UnregisterHotKey,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetMessageW, MSG, PM_NOREMOVE, PeekMessageW, WM_HOTKEY,
    };

    const HOTKEY_ID: i32 = 1;
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<u32, String>>(1);

    let spawn_res = std::thread::Builder::new()
        .name("airbornesis-hotkey".to_string())
        .spawn(move || {
            let mut mods = MOD_NOREPEAT;
            if parsed.ctrl {
                mods |= MOD_CONTROL;
            }
            if parsed.shift {
                mods |= MOD_SHIFT;
            }
            if parsed.alt {
                mods |= MOD_ALT;
            }
            if parsed.meta {
                mods |= MOD_WIN;
            }
            let modifiers: HOT_KEY_MODIFIERS = mods;

            let mut msg = MSG::default();
            // SAFETY: Creating the thread's Win32 message queue before sharing `tid` ensures
            // `PostThreadMessageW` from the parent thread never races with queue creation.
            unsafe {
                let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
            }
            // SAFETY: `GetCurrentThreadId` has no preconditions and returns this thread's Win32 ID.
            let tid = unsafe { GetCurrentThreadId() };

            // SAFETY: `hwnd = None` registers the hotkey on the calling thread's message queue.
            if let Err(err) = unsafe { RegisterHotKey(None, HOTKEY_ID, modifiers, parsed.key_code) }
            {
                let _ = init_tx.send(Err(format!("RegisterHotKey failed: {err}")));
                return;
            }

            let _ = init_tx.send(Ok(tid));

            while !stop_clone.load(Ordering::Acquire) {
                // SAFETY: `msg` is a valid mutable `MSG` on stack and `hwnd = None` reads messages
                // for the calling thread until `WM_QUIT` (`ret == 0`) or error (`ret == -1`).
                let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
                if ret.0 <= 0 {
                    break;
                }
                if msg.message == WM_HOTKEY && msg.wParam.0 == HOTKEY_ID as usize {
                    on_trigger();
                }
            }

            // SAFETY: Matches the successful `RegisterHotKey(None, HOTKEY_ID, ...)` on this thread.
            unsafe {
                let _ = UnregisterHotKey(None, HOTKEY_ID);
            }
        });

    let Ok(handle) = spawn_res else {
        return GlobalHotkeyGuard {
            status: HotkeyStatus::Failed("failed to spawn hotkey thread".to_string()),
            stop_flag,
            thread_id: None,
            thread: None,
        };
    };

    match init_rx.recv() {
        Ok(Ok(tid)) => GlobalHotkeyGuard {
            status: HotkeyStatus::Active(hotkey_spec.to_string()),
            stop_flag,
            thread_id: Some(tid),
            thread: Some(handle),
        },
        Ok(Err(err)) => {
            let _ = handle.join();
            GlobalHotkeyGuard {
                status: HotkeyStatus::Failed(err),
                stop_flag,
                thread_id: None,
                thread: None,
            }
        }
        Err(_) => {
            let _ = handle.join();
            GlobalHotkeyGuard {
                status: HotkeyStatus::Failed("hotkey thread exited during init".to_string()),
                stop_flag,
                thread_id: None,
                thread: None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hotkey_spec_handles_default_and_function_keys() {
        let default_spec = parse_hotkey_spec("Ctrl+Shift+Alt+A").expect("parse default hotkey");
        assert!(default_spec.ctrl);
        assert!(default_spec.shift);
        assert!(default_spec.alt);
        assert!(!default_spec.meta);
        assert_eq!(default_spec.key_code, u32::from(b'A'));

        let fn_spec = parse_hotkey_spec("Super+F12").expect("parse F12");
        assert!(fn_spec.meta);
        assert_eq!(fn_spec.key_code, 0x7B);

        assert!(parse_hotkey_spec("Ctrl+Shift").is_err());
    }
}

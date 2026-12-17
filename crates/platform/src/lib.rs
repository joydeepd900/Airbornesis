//! Platform abstraction layer for camera capture, OS input injection, and hotkeys.

pub mod camera;
pub mod error;
pub mod hotkey;
pub mod input;
pub mod touchpad;

#[cfg(target_os = "linux")]
pub mod linux_input;
#[cfg(target_os = "windows")]
pub mod windows_input;

pub use camera::{
    CameraDeviceInfo, CameraFactory, CameraSource, LatestFrameMailbox, NokhwaCamera,
    NokhwaCameraFactory, RawFrame, enumerate_cameras,
};
pub use error::PlatformError;
pub use hotkey::{GlobalHotkeyGuard, HotkeySpec, HotkeyStatus, parse_hotkey_spec};
pub use input::{
    InputInjector, LegacyWheelAccumulator, LinuxDesktopEnv, UinputHealth, check_uinput_health,
    create_input_injector, detect_linux_desktop_env, dispatch_actions,
    dispatch_actions_with_workspace_shortcut, linux_workspace_shortcut_keys_label,
    normalized_to_u16, parse_linux_desktop_env, resolve_linux_workspace_shortcut, shortcut_keys,
    shortcut_keys_for,
};
pub use touchpad::{
    map_windows_touchpad_slide_value, map_windows_touchpad_slides, read_touchpad_swipe_setting,
};

#[cfg(target_os = "linux")]
pub use linux_input::{LinuxUinputDiagnostics, probe_uinput_diagnostics};

/// Attaches to the parent console on Windows when a `windows_subsystem = "windows"` release
/// binary is launched with CLI flags (`--doctor`, `--help`, `--headless`) without redirected I/O.
pub fn attach_parent_console_if_needed() {
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
        use windows::Win32::System::Console::{
            ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
        };
        let has_handle = |std_id| {
            // SAFETY: `GetStdHandle` accepts a constant `STD_HANDLE` selector and returns a
            // process-owned pseudo-handle (or error) without dereferencing any caller pointer.
            match unsafe { GetStdHandle(std_id) } {
                Ok(h) => h != HANDLE::default() && h != INVALID_HANDLE_VALUE,
                Err(_) => false,
            }
        };
        if !has_handle(STD_OUTPUT_HANDLE) && !has_handle(STD_ERROR_HANDLE) {
            // SAFETY: `ATTACH_PARENT_PROCESS` asks Windows to attach to the spawning console
            // if one exists; failure (such as GUI launch without a parent console) is benign.
            unsafe {
                let _ = AttachConsole(ATTACH_PARENT_PROCESS);
            }
        }
    }
}

pub fn crate_name() -> &'static str {
    "airbornesis-platform"
}

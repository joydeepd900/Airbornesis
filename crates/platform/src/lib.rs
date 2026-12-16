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
    InputInjector, LegacyWheelAccumulator, UinputHealth, check_uinput_health,
    create_input_injector, dispatch_actions, normalized_to_u16, shortcut_keys,
};
pub use touchpad::{
    map_windows_touchpad_slide_value, map_windows_touchpad_slides, read_touchpad_swipe_setting,
};

pub fn crate_name() -> &'static str {
    "airbornesis-platform"
}

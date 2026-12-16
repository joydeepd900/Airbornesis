use airbornesis_core::{SwipeHorizontalAction, SwipeVerticalAction, TouchpadSwipeSyncStatus};

fn resolve_windows_slide_mode(
    label: &str,
    raw: Option<u32>,
    default_horiz: SwipeHorizontalAction,
    default_vert: SwipeVerticalAction,
) -> (
    SwipeHorizontalAction,
    SwipeVerticalAction,
    String,
    Option<String>,
) {
    let default_desc = match default_horiz {
        SwipeHorizontalAction::AltTab => "Switch apps and show desktop",
        SwipeHorizontalAction::VirtualDesktop => "Switch desktops and show desktop",
        _ => "Default",
    };
    match raw {
        Some(0) => (
            SwipeHorizontalAction::Disabled,
            SwipeVerticalAction::Disabled,
            format!("{label} (0): Nothing"),
            None,
        ),
        Some(1) => (
            SwipeHorizontalAction::AltTab,
            SwipeVerticalAction::Overview,
            format!("{label} (1): Switch apps and show desktop"),
            None,
        ),
        Some(2) => (
            SwipeHorizontalAction::VirtualDesktop,
            SwipeVerticalAction::Overview,
            format!("{label} (2): Switch desktops and show desktop"),
            None,
        ),
        Some(3) => (
            SwipeHorizontalAction::MediaTracks,
            SwipeVerticalAction::Volume,
            format!("{label} (3): Change audio and volume"),
            None,
        ),
        Some(other) => (
            default_horiz,
            default_vert,
            format!("{label} ({other}): Unknown mode (unsupported)"),
            Some(format!(
                "Unsupported: Windows Touchpad {label} mode ({other}) — falling back to Windows default"
            )),
        ),
        None => (
            default_horiz,
            default_vert,
            format!("{label}: Windows default ({default_desc})"),
            None,
        ),
    }
}

/// Maps Windows 11 `PrecisionTouchPad\ThreeFingerSlideEnabled` and `FourFingerSlideEnabled`
/// registry values onto Airbornesis 3-finger (Pinky) and 4-finger (Index) swipe actions.
#[must_use]
pub fn map_windows_touchpad_slides(
    raw_three: Option<u32>,
    raw_four: Option<u32>,
) -> TouchpadSwipeSyncStatus {
    let (h3, v3, d3, u3) = resolve_windows_slide_mode(
        "3-Finger",
        raw_three,
        SwipeHorizontalAction::AltTab,
        SwipeVerticalAction::Overview,
    );
    let (h4, v4, d4, u4) = resolve_windows_slide_mode(
        "4-Finger",
        raw_four,
        SwipeHorizontalAction::VirtualDesktop,
        SwipeVerticalAction::Overview,
    );

    let unsupported_note = match (u3, u4) {
        (Some(a), Some(b)) => Some(format!("{a}; {b}")),
        (a, b) => a.or(b),
    };

    TouchpadSwipeSyncStatus {
        supported: true,
        detected_raw_value: raw_three,
        resolved_horizontal: h3,
        resolved_vertical: v3,
        four_finger_detected_raw_value: raw_four,
        resolved_four_finger_horizontal: h4,
        resolved_four_finger_vertical: v4,
        unsupported_note,
        detail: format!("{d3} | {d4}"),
    }
}

/// Maps a single Windows 11 `PrecisionTouchPad\ThreeFingerSlideEnabled` registry value,
/// using Windows's 4-finger default when only 3-finger state is supplied.
#[must_use]
pub fn map_windows_touchpad_slide_value(raw: Option<u32>) -> TouchpadSwipeSyncStatus {
    map_windows_touchpad_slides(raw, None)
}

/// Reads OS Precision Touchpad 3-finger and 4-finger swipe settings when available.
#[must_use]
pub fn read_touchpad_swipe_setting() -> TouchpadSwipeSyncStatus {
    #[cfg(target_os = "windows")]
    {
        let raw_three = read_windows_touchpad_dword("ThreeFingerSlideEnabled");
        let raw_four = read_windows_touchpad_dword("FourFingerSlideEnabled");
        map_windows_touchpad_slides(raw_three, raw_four)
    }
    #[cfg(not(target_os = "windows"))]
    {
        TouchpadSwipeSyncStatus {
            supported: false,
            detail: "Windows Touchpad sync is only available on Windows 11".to_string(),
            ..TouchpadSwipeSyncStatus::default()
        }
    }
}

#[cfg(target_os = "windows")]
fn read_windows_touchpad_dword(value_name: &str) -> Option<u32> {
    use core::ffi::c_void;
    use std::mem::size_of;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
    use windows::core::PCWSTR;

    let subkey: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\PrecisionTouchPad\0"
        .encode_utf16()
        .collect();
    let value_utf16: Vec<u16> = value_name
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut data: u32 = 0;
    let mut size: u32 = size_of::<u32>() as u32;

    // SAFETY: `subkey` and `value_utf16` are valid null-terminated UTF-16 buffers,
    // `data` is a stack-allocated `u32` whose byte size is passed accurately via `size`,
    // and `RRF_RT_REG_DWORD` restricts output writes to `<= 4` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            PCWSTR::from_raw(subkey.as_ptr()),
            PCWSTR::from_raw(value_utf16.as_ptr()),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut data as *mut u32).cast::<c_void>()),
            Some(&mut size),
        )
    };

    if status == ERROR_SUCCESS && size == size_of::<u32>() as u32 {
        Some(data)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_touchpad_slide_mapping_covers_all_modes_and_unsupported_fallback() {
        let disabled = map_windows_touchpad_slide_value(Some(0));
        assert!(disabled.supported);
        assert_eq!(
            disabled.resolved_horizontal,
            SwipeHorizontalAction::Disabled
        );
        assert_eq!(disabled.resolved_vertical, SwipeVerticalAction::Disabled);
        assert!(disabled.unsupported_note.is_none());

        let apps = map_windows_touchpad_slide_value(Some(1));
        assert_eq!(apps.resolved_horizontal, SwipeHorizontalAction::AltTab);
        assert_eq!(apps.resolved_vertical, SwipeVerticalAction::Overview);
        assert!(apps.unsupported_note.is_none());

        let desktops = map_windows_touchpad_slide_value(Some(2));
        assert_eq!(
            desktops.resolved_horizontal,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(desktops.resolved_vertical, SwipeVerticalAction::Overview);
        assert!(desktops.unsupported_note.is_none());

        let audio = map_windows_touchpad_slide_value(Some(3));
        assert_eq!(
            audio.resolved_horizontal,
            SwipeHorizontalAction::MediaTracks
        );
        assert_eq!(audio.resolved_vertical, SwipeVerticalAction::Volume);
        assert!(audio.unsupported_note.is_none());

        let missing = map_windows_touchpad_slide_value(None);
        assert_eq!(missing.resolved_horizontal, SwipeHorizontalAction::AltTab);
        assert_eq!(missing.resolved_vertical, SwipeVerticalAction::Overview);
        assert!(missing.unsupported_note.is_none());

        let unknown = map_windows_touchpad_slide_value(Some(99));
        assert_eq!(unknown.resolved_horizontal, SwipeHorizontalAction::AltTab);
        assert!(unknown.unsupported_note.is_some());
    }

    #[test]
    fn windows_four_finger_touchpad_slide_mapping_covers_defaults_and_modes() {
        let defaults = map_windows_touchpad_slides(None, None);
        assert!(defaults.supported);
        assert_eq!(defaults.resolved_horizontal, SwipeHorizontalAction::AltTab);
        assert_eq!(defaults.resolved_vertical, SwipeVerticalAction::Overview);
        assert_eq!(
            defaults.resolved_four_finger_horizontal,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(
            defaults.resolved_four_finger_vertical,
            SwipeVerticalAction::Overview
        );
        assert!(defaults.unsupported_note.is_none());

        let audio_four = map_windows_touchpad_slides(Some(1), Some(3));
        assert_eq!(audio_four.detected_raw_value, Some(1));
        assert_eq!(audio_four.four_finger_detected_raw_value, Some(3));
        assert_eq!(
            audio_four.resolved_horizontal,
            SwipeHorizontalAction::AltTab
        );
        assert_eq!(
            audio_four.resolved_four_finger_horizontal,
            SwipeHorizontalAction::MediaTracks
        );
        assert_eq!(
            audio_four.resolved_four_finger_vertical,
            SwipeVerticalAction::Volume
        );
        assert!(audio_four.unsupported_note.is_none());

        let off_four = map_windows_touchpad_slides(Some(2), Some(0));
        assert_eq!(
            off_four.resolved_horizontal,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(
            off_four.resolved_four_finger_horizontal,
            SwipeHorizontalAction::Disabled
        );
        assert_eq!(
            off_four.resolved_four_finger_vertical,
            SwipeVerticalAction::Disabled
        );

        let mixed_unknown = map_windows_touchpad_slides(Some(2), Some(77));
        assert_eq!(
            mixed_unknown.resolved_four_finger_horizontal,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert!(mixed_unknown.unsupported_note.is_some());
    }
}

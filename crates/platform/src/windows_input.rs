use std::mem::size_of;
use std::thread;
use std::time::Duration;

use airbornesis_core::{MouseButton, VirtualKey};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS, KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, MOUSE_EVENT_FLAGS,
    MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, MapVirtualKeyW,
    SendInput, VIRTUAL_KEY, VK_D, VK_DOWN, VK_ESCAPE, VK_LCONTROL, VK_LEFT, VK_LMENU, VK_LSHIFT,
    VK_LWIN, VK_MEDIA_NEXT_TRACK, VK_MEDIA_PREV_TRACK, VK_NEXT, VK_OEM_MINUS, VK_OEM_PLUS,
    VK_PRIOR, VK_RIGHT, VK_TAB, VK_UP, VK_VOLUME_DOWN, VK_VOLUME_UP,
};

use crate::error::PlatformError;
use crate::input::{InputInjector, apply_zoom_ctrl_transition, normalized_to_u16};

const BTN_LEFT_BIT: u8 = 1 << 0;
const BTN_RIGHT_BIT: u8 = 1 << 1;
const BTN_MIDDLE_BIT: u8 = 1 << 2;
const MOD_META_BIT: u8 = 1 << 0;
const MOD_CTRL_BIT: u8 = 1 << 1;
const MOD_ALT_BIT: u8 = 1 << 2;
const MOD_SHIFT_BIT: u8 = 1 << 3;

pub struct WindowsInputInjector {
    pressed_buttons: u8,
    held_modifiers: u8,
}

impl Default for WindowsInputInjector {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsInputInjector {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pressed_buttons: 0,
            held_modifiers: 0,
        }
    }

    fn send_inputs(inputs: &[INPUT]) -> Result<(), PlatformError> {
        if inputs.is_empty() {
            return Ok(());
        }
        // SAFETY: `inputs` is a valid non-null slice of initialized Win32 `INPUT` structs,
        // `inputs.len()` fits in `u32`, and `size_of::<INPUT>()` is passed accurately as `cbSize`.
        let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
        if sent != inputs.len() as u32 {
            return Err(PlatformError::InputSend(format!(
                "SendInput dispatched {sent} of {} events (last OS error: {})",
                inputs.len(),
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn mouse_input(dx: i32, dy: i32, mouse_data: u32, flags: MOUSE_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn key_input(vk: VIRTUAL_KEY, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        let combined_flags = key_input_flags(vk, flags);
        // SAFETY: `MapVirtualKeyW` takes scalar value arguments (`vk.0` and `MAPVK_VK_TO_VSC`)
        // with no pointers or borrowed memory.
        let scan = unsafe { MapVirtualKeyW(u32::from(vk.0), MAPVK_VK_TO_VSC) } as u16;
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: combined_flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }
}

impl Drop for WindowsInputInjector {
    fn drop(&mut self) {
        self.release_all();
    }
}

impl InputInjector for WindowsInputInjector {
    fn move_relative(&mut self, dx: i32, dy: i32) -> Result<(), PlatformError> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        Self::send_inputs(&[Self::mouse_input(dx, dy, 0, MOUSEEVENTF_MOVE)])
    }

    fn move_absolute(&mut self, nx: f32, ny: f32) -> Result<(), PlatformError> {
        let abs_x = i32::from(normalized_to_u16(nx));
        let abs_y = i32::from(normalized_to_u16(ny));
        Self::send_inputs(&[Self::mouse_input(
            abs_x,
            abs_y,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])
    }

    fn mouse_button(&mut self, button: MouseButton, pressed: bool) -> Result<(), PlatformError> {
        let bit = button_bit(button);
        let is_currently_pressed = (self.pressed_buttons & bit) != 0;
        if pressed == is_currently_pressed {
            return Ok(());
        }

        let flag = match (button, pressed) {
            (MouseButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
            (MouseButton::Left, false) => MOUSEEVENTF_LEFTUP,
            (MouseButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
            (MouseButton::Right, false) => MOUSEEVENTF_RIGHTUP,
            (MouseButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
            (MouseButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
        };

        Self::send_inputs(&[Self::mouse_input(0, 0, 0, flag)])?;
        if pressed {
            self.pressed_buttons |= bit;
        } else {
            self.pressed_buttons &= !bit;
        }
        Ok(())
    }

    fn scroll(&mut self, dx_hi_res: i32, dy_hi_res: i32) -> Result<(), PlatformError> {
        let mut events = [Self::mouse_input(0, 0, 0, MOUSE_EVENT_FLAGS(0)); 2];
        let mut count = 0usize;
        if dy_hi_res != 0 {
            events[count] = Self::mouse_input(0, 0, dy_hi_res as u32, MOUSEEVENTF_WHEEL);
            count += 1;
        }
        if dx_hi_res != 0 {
            events[count] = Self::mouse_input(0, 0, dx_hi_res as u32, MOUSEEVENTF_HWHEEL);
            count += 1;
        }
        Self::send_inputs(&events[..count])
    }

    fn key_combo(&mut self, keys: &[VirtualKey]) -> Result<(), PlatformError> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut downs = Vec::with_capacity(keys.len());
        let mut ups = Vec::with_capacity(keys.len());
        let mut mod_mask = 0u8;
        for &key in keys {
            mod_mask |= modifier_bit(key);
            downs.push(Self::key_input(to_virtual_key(key), KEYBD_EVENT_FLAGS(0)));
        }
        for &key in keys.iter().rev() {
            ups.push(Self::key_input(to_virtual_key(key), KEYEVENTF_KEYUP));
        }

        self.held_modifiers |= mod_mask;
        Self::send_inputs(&downs)?;
        if keys.len() >= 2 {
            // Brief dwell ensures Windows 11 Task Switcher / Shell registers Alt+Tab and Win combos.
            thread::sleep(Duration::from_millis(20));
        }
        let res = Self::send_inputs(&ups);
        if res.is_ok() {
            self.held_modifiers &= !mod_mask;
        }
        res
    }

    fn zoom_wheel(&mut self, delta_hi_res: i32) -> Result<(), PlatformError> {
        if delta_hi_res == 0 {
            return Ok(());
        }
        let wheel = Self::mouse_input(0, 0, delta_hi_res as u32, MOUSEEVENTF_WHEEL);
        if (self.held_modifiers & MOD_CTRL_BIT) != 0 {
            return Self::send_inputs(&[wheel]);
        }
        self.held_modifiers |= MOD_CTRL_BIT;
        Self::send_inputs(&[Self::key_input(VK_LCONTROL, KEYBD_EVENT_FLAGS(0)), wheel])?;
        thread::sleep(Duration::from_millis(8));
        let release = Self::send_inputs(&[Self::key_input(VK_LCONTROL, KEYEVENTF_KEYUP)]);
        if release.is_ok() {
            self.held_modifiers &= !MOD_CTRL_BIT;
        }
        release
    }

    fn set_zoom_modifier(&mut self, held: bool) -> Result<(), PlatformError> {
        apply_zoom_ctrl_transition(
            &mut self.held_modifiers,
            MOD_CTRL_BIT,
            held,
            |down| {
                let flags = if down {
                    KEYBD_EVENT_FLAGS(0)
                } else {
                    KEYEVENTF_KEYUP
                };
                Self::send_inputs(&[Self::key_input(VK_LCONTROL, flags)])
            },
            || thread::sleep(Duration::from_millis(4)),
        )
    }

    fn release_all(&mut self) {
        let mut events = [Self::mouse_input(0, 0, 0, MOUSE_EVENT_FLAGS(0)); 7];
        let mut count = 0usize;

        for (bit, flag) in [
            (BTN_LEFT_BIT, MOUSEEVENTF_LEFTUP),
            (BTN_RIGHT_BIT, MOUSEEVENTF_RIGHTUP),
            (BTN_MIDDLE_BIT, MOUSEEVENTF_MIDDLEUP),
        ] {
            if (self.pressed_buttons & bit) != 0 {
                events[count] = Self::mouse_input(0, 0, 0, flag);
                count += 1;
            }
        }
        for (bit, vk) in [
            (MOD_META_BIT, VK_LWIN),
            (MOD_CTRL_BIT, VK_LCONTROL),
            (MOD_ALT_BIT, VK_LMENU),
            (MOD_SHIFT_BIT, VK_LSHIFT),
        ] {
            if (self.held_modifiers & bit) != 0 {
                events[count] = Self::key_input(vk, KEYEVENTF_KEYUP);
                count += 1;
            }
        }

        self.pressed_buttons = 0;
        self.held_modifiers = 0;
        let _ = Self::send_inputs(&events[..count]);
    }
}

fn modifier_bit(key: VirtualKey) -> u8 {
    match key {
        VirtualKey::Meta => MOD_META_BIT,
        VirtualKey::Ctrl => MOD_CTRL_BIT,
        VirtualKey::Alt => MOD_ALT_BIT,
        VirtualKey::Shift => MOD_SHIFT_BIT,
        _ => 0,
    }
}

fn button_bit(button: MouseButton) -> u8 {
    match button {
        MouseButton::Left => BTN_LEFT_BIT,
        MouseButton::Right => BTN_RIGHT_BIT,
        MouseButton::Middle => BTN_MIDDLE_BIT,
    }
}

fn to_virtual_key(key: VirtualKey) -> VIRTUAL_KEY {
    match key {
        VirtualKey::Meta => VK_LWIN,
        VirtualKey::Ctrl => VK_LCONTROL,
        VirtualKey::Alt => VK_LMENU,
        VirtualKey::Shift => VK_LSHIFT,
        VirtualKey::Tab => VK_TAB,
        VirtualKey::Escape => VK_ESCAPE,
        VirtualKey::Left => VK_LEFT,
        VirtualKey::Right => VK_RIGHT,
        VirtualKey::Up => VK_UP,
        VirtualKey::Down => VK_DOWN,
        VirtualKey::Equal => VK_OEM_PLUS,
        VirtualKey::Minus => VK_OEM_MINUS,
        VirtualKey::D => VK_D,
        VirtualKey::PageUp => VK_PRIOR,
        VirtualKey::PageDown => VK_NEXT,
        VirtualKey::VolumeUp => VK_VOLUME_UP,
        VirtualKey::VolumeDown => VK_VOLUME_DOWN,
        VirtualKey::MediaNext => VK_MEDIA_NEXT_TRACK,
        VirtualKey::MediaPrev => VK_MEDIA_PREV_TRACK,
    }
}

fn key_input_flags(vk: VIRTUAL_KEY, flags: KEYBD_EVENT_FLAGS) -> KEYBD_EVENT_FLAGS {
    if is_extended_vk(vk) {
        flags | KEYEVENTF_EXTENDEDKEY
    } else {
        flags
    }
}

fn is_extended_vk(vk: VIRTUAL_KEY) -> bool {
    matches!(
        vk,
        VK_LEFT
            | VK_RIGHT
            | VK_UP
            | VK_DOWN
            | VK_PRIOR
            | VK_NEXT
            | VK_VOLUME_UP
            | VK_VOLUME_DOWN
            | VK_MEDIA_NEXT_TRACK
            | VK_MEDIA_PREV_TRACK
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_virtual_keys_include_volume_and_media_controls() {
        assert_eq!(to_virtual_key(VirtualKey::VolumeUp), VK_VOLUME_UP);
        assert_eq!(to_virtual_key(VirtualKey::VolumeDown), VK_VOLUME_DOWN);
        assert_eq!(to_virtual_key(VirtualKey::MediaNext), VK_MEDIA_NEXT_TRACK);
        assert_eq!(to_virtual_key(VirtualKey::MediaPrev), VK_MEDIA_PREV_TRACK);
        assert_eq!(to_virtual_key(VirtualKey::Up), VK_UP);
        assert_eq!(to_virtual_key(VirtualKey::Down), VK_DOWN);
        assert_eq!(to_virtual_key(VirtualKey::Escape), VK_ESCAPE);
    }

    #[test]
    fn windows_volume_and_media_keys_set_extended_flag() {
        for vk in [
            VK_VOLUME_UP,
            VK_VOLUME_DOWN,
            VK_MEDIA_NEXT_TRACK,
            VK_MEDIA_PREV_TRACK,
        ] {
            assert!(
                key_input_flags(vk, KEYBD_EVENT_FLAGS(0)).contains(KEYEVENTF_EXTENDEDKEY),
                "{vk:?} must include KEYEVENTF_EXTENDEDKEY"
            );
        }
        assert!(
            !key_input_flags(VK_TAB, KEYBD_EVENT_FLAGS(0)).contains(KEYEVENTF_EXTENDEDKEY),
            "VK_TAB must not include KEYEVENTF_EXTENDEDKEY"
        );
        assert!(
            !key_input_flags(VK_ESCAPE, KEYBD_EVENT_FLAGS(0)).contains(KEYEVENTF_EXTENDEDKEY),
            "VK_ESCAPE must not include KEYEVENTF_EXTENDEDKEY"
        );
    }

    #[test]
    fn windows_modifier_mask_tracks_all_combo_modifiers() {
        assert_eq!(modifier_bit(VirtualKey::Meta), MOD_META_BIT);
        assert_eq!(modifier_bit(VirtualKey::Ctrl), MOD_CTRL_BIT);
        assert_eq!(modifier_bit(VirtualKey::Alt), MOD_ALT_BIT);
        assert_eq!(modifier_bit(VirtualKey::Shift), MOD_SHIFT_BIT);
        assert_eq!(modifier_bit(VirtualKey::Tab), 0);
    }

    #[test]
    fn windows_zoom_modifier_tracks_ctrl_bit_for_release_all() {
        let mut held = 0u8;
        assert!(crate::input::sync_zoom_ctrl_bit(
            &mut held,
            MOD_CTRL_BIT,
            true
        ));
        assert_ne!(held & MOD_CTRL_BIT, 0);
        assert!(!crate::input::sync_zoom_ctrl_bit(
            &mut held,
            MOD_CTRL_BIT,
            true
        ));
        assert!(crate::input::sync_zoom_ctrl_bit(
            &mut held,
            MOD_CTRL_BIT,
            false
        ));
        assert_eq!(held & MOD_CTRL_BIT, 0);
        assert!(!crate::input::sync_zoom_ctrl_bit(
            &mut held,
            MOD_CTRL_BIT,
            false
        ));
    }
}

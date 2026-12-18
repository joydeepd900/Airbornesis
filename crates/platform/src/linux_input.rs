use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::Path;
use std::thread;
use std::time::Duration;

use airbornesis_core::{MouseButton, VirtualKey};
use evdev::uinput::VirtualDevice;
use evdev::{
    AbsInfo, AbsoluteAxisCode, AttributeSet, EventType, InputEvent, KeyCode, PropType,
    RelativeAxisCode, UinputAbsSetup,
};

use crate::error::PlatformError;
use crate::input::{
    InputInjector, LegacyWheelAccumulator, UinputHealth, apply_zoom_ctrl_transition,
    normalized_to_u16,
};

const BTN_LEFT_BIT: u8 = 1 << 0;
const BTN_RIGHT_BIT: u8 = 1 << 1;
const BTN_MIDDLE_BIT: u8 = 1 << 2;
const MOD_META_BIT: u8 = 1 << 0;
const MOD_CTRL_BIT: u8 = 1 << 1;
const MOD_ALT_BIT: u8 = 1 << 2;
const MOD_SHIFT_BIT: u8 = 1 << 3;
const UDEV_RULE_PATH: &str = "/etc/udev/rules.d/99-airbornesis-uinput.rules";

pub struct LinuxInputInjector {
    rel_device: VirtualDevice,
    abs_device: Option<VirtualDevice>,
    wheel_acc: LegacyWheelAccumulator,
    pressed_buttons: u8,
    held_modifiers: u8,
}

impl LinuxInputInjector {
    pub fn new() -> Result<Self, PlatformError> {
        let mut rel_axes = AttributeSet::<RelativeAxisCode>::new();
        rel_axes.insert(RelativeAxisCode::REL_X);
        rel_axes.insert(RelativeAxisCode::REL_Y);
        rel_axes.insert(RelativeAxisCode::REL_WHEEL);
        rel_axes.insert(RelativeAxisCode::REL_WHEEL_HI_RES);
        rel_axes.insert(RelativeAxisCode::REL_HWHEEL);
        rel_axes.insert(RelativeAxisCode::REL_HWHEEL_HI_RES);

        let mut keys = AttributeSet::<KeyCode>::new();
        keys.insert(KeyCode::BTN_LEFT);
        keys.insert(KeyCode::BTN_RIGHT);
        keys.insert(KeyCode::BTN_MIDDLE);
        keys.insert(KeyCode::KEY_LEFTMETA);
        keys.insert(KeyCode::KEY_LEFTCTRL);
        keys.insert(KeyCode::KEY_LEFTALT);
        keys.insert(KeyCode::KEY_LEFTSHIFT);
        keys.insert(KeyCode::KEY_TAB);
        keys.insert(KeyCode::KEY_ESC);
        keys.insert(KeyCode::KEY_LEFT);
        keys.insert(KeyCode::KEY_RIGHT);
        keys.insert(KeyCode::KEY_UP);
        keys.insert(KeyCode::KEY_DOWN);
        keys.insert(KeyCode::KEY_EQUAL);
        keys.insert(KeyCode::KEY_MINUS);
        keys.insert(KeyCode::KEY_D);
        keys.insert(KeyCode::KEY_PAGEUP);
        keys.insert(KeyCode::KEY_PAGEDOWN);
        keys.insert(KeyCode::KEY_VOLUMEUP);
        keys.insert(KeyCode::KEY_VOLUMEDOWN);
        keys.insert(KeyCode::KEY_NEXTSONG);
        keys.insert(KeyCode::KEY_PREVIOUSSONG);

        let rel_device = VirtualDevice::builder()
            .map_err(map_uinput_err)?
            .name("Airbornesis Relative Pointer & Keys")
            .with_relative_axes(&rel_axes)
            .map_err(map_uinput_err)?
            .with_keys(&keys)
            .map_err(map_uinput_err)?
            .build()
            .map_err(map_uinput_err)?;

        Ok(Self {
            rel_device,
            abs_device: None,
            wheel_acc: LegacyWheelAccumulator::default(),
            pressed_buttons: 0,
            held_modifiers: 0,
        })
    }

    fn ensure_abs_device(&mut self) -> Result<&mut VirtualDevice, PlatformError> {
        if self.abs_device.is_none() {
            let mut abs_keys = AttributeSet::<KeyCode>::new();
            abs_keys.insert(KeyCode::BTN_LEFT);
            abs_keys.insert(KeyCode::BTN_RIGHT);
            abs_keys.insert(KeyCode::BTN_MIDDLE);

            let mut props = AttributeSet::<PropType>::new();
            props.insert(PropType::DIRECT);

            let abs_info = AbsInfo::new(0, 0, 65535, 0, 0, 0);
            let abs_x = UinputAbsSetup::new(AbsoluteAxisCode::ABS_X, abs_info);
            let abs_y = UinputAbsSetup::new(AbsoluteAxisCode::ABS_Y, abs_info);

            let dev = VirtualDevice::builder()
                .map_err(map_uinput_err)?
                .name("Airbornesis Absolute Pointer")
                .with_keys(&abs_keys)
                .map_err(map_uinput_err)?
                .with_absolute_axis(&abs_x)
                .map_err(map_uinput_err)?
                .with_absolute_axis(&abs_y)
                .map_err(map_uinput_err)?
                .with_properties(&props)
                .map_err(map_uinput_err)?
                .build()
                .map_err(map_uinput_err)?;

            self.abs_device = Some(dev);
        }

        self.abs_device
            .as_mut()
            .ok_or_else(|| PlatformError::InputInit("absolute uinput device unavailable".into()))
    }

    fn emit_rel(&mut self, events: &[InputEvent]) -> Result<(), PlatformError> {
        if events.is_empty() {
            return Ok(());
        }
        self.rel_device
            .emit(events)
            .map_err(|err| PlatformError::InputSend(err.to_string()))
    }

    fn emit_zoom_wheel_only(&mut self, delta_hi_res: i32) -> Result<(), PlatformError> {
        let (_, legacy_y) = self.wheel_acc.push(0, delta_hi_res);
        let mut events = [InputEvent::new(0, 0, 0); 2];
        events[0] = InputEvent::new(
            EventType::RELATIVE.0,
            RelativeAxisCode::REL_WHEEL_HI_RES.0,
            delta_hi_res,
        );
        let count = if legacy_y != 0 {
            events[1] = InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_WHEEL.0,
                legacy_y,
            );
            2
        } else {
            1
        };
        self.emit_rel(&events[..count])
    }
}

impl Drop for LinuxInputInjector {
    fn drop(&mut self) {
        self.release_all();
    }
}

impl InputInjector for LinuxInputInjector {
    fn move_relative(&mut self, dx: i32, dy: i32) -> Result<(), PlatformError> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        let mut events = [InputEvent::new(0, 0, 0); 2];
        let mut count = 0usize;
        if dx != 0 {
            events[count] = InputEvent::new(EventType::RELATIVE.0, RelativeAxisCode::REL_X.0, dx);
            count += 1;
        }
        if dy != 0 {
            events[count] = InputEvent::new(EventType::RELATIVE.0, RelativeAxisCode::REL_Y.0, dy);
            count += 1;
        }
        self.emit_rel(&events[..count])
    }

    fn move_absolute(&mut self, nx: f32, ny: f32) -> Result<(), PlatformError> {
        let x = i32::from(normalized_to_u16(nx));
        let y = i32::from(normalized_to_u16(ny));
        let dev = self.ensure_abs_device()?;
        dev.emit(&[
            InputEvent::new(EventType::ABSOLUTE.0, AbsoluteAxisCode::ABS_X.0, x),
            InputEvent::new(EventType::ABSOLUTE.0, AbsoluteAxisCode::ABS_Y.0, y),
        ])
        .map_err(|err| PlatformError::InputSend(err.to_string()))
    }

    fn mouse_button(&mut self, button: MouseButton, pressed: bool) -> Result<(), PlatformError> {
        let bit = button_bit(button);
        let is_currently_pressed = (self.pressed_buttons & bit) != 0;
        if pressed == is_currently_pressed {
            return Ok(());
        }

        let code = to_btn_code(button);
        let val = i32::from(pressed);
        self.emit_rel(&[InputEvent::new(EventType::KEY.0, code.0, val)])?;

        if pressed {
            self.pressed_buttons |= bit;
        } else {
            self.pressed_buttons &= !bit;
        }
        Ok(())
    }

    fn scroll(&mut self, dx_hi_res: i32, dy_hi_res: i32) -> Result<(), PlatformError> {
        let (legacy_x, legacy_y) = self.wheel_acc.push(dx_hi_res, dy_hi_res);
        let mut events = [InputEvent::new(0, 0, 0); 4];
        let mut count = 0usize;

        if dy_hi_res != 0 {
            events[count] = InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_WHEEL_HI_RES.0,
                dy_hi_res,
            );
            count += 1;
        }
        if legacy_y != 0 {
            events[count] = InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_WHEEL.0,
                legacy_y,
            );
            count += 1;
        }
        if dx_hi_res != 0 {
            events[count] = InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_HWHEEL_HI_RES.0,
                dx_hi_res,
            );
            count += 1;
        }
        if legacy_x != 0 {
            events[count] = InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_HWHEEL.0,
                legacy_x,
            );
            count += 1;
        }

        self.emit_rel(&events[..count])
    }

    fn key_combo(&mut self, keys: &[VirtualKey]) -> Result<(), PlatformError> {
        if keys.is_empty() {
            return Ok(());
        }
        if keys.len() == 1 {
            let k = keys[0];
            let mod_mask = modifier_bit(k);
            let code = to_key_code(k).0;
            self.held_modifiers |= mod_mask;
            self.emit_rel(&[InputEvent::new(EventType::KEY.0, code, 1)])?;
            thread::sleep(Duration::from_millis(12));
            let res = self.emit_rel(&[InputEvent::new(EventType::KEY.0, code, 0)]);
            if res.is_ok() {
                self.held_modifiers &= !mod_mask;
            } else {
                self.release_all();
            }
            return res;
        }

        let (prefix, last) = keys.split_at(keys.len() - 1);
        let mut prefix_downs = Vec::with_capacity(prefix.len());
        let mut prefix_ups = Vec::with_capacity(prefix.len());
        let mut mod_mask = 0u8;
        for &k in prefix {
            mod_mask |= modifier_bit(k);
            prefix_downs.push(InputEvent::new(EventType::KEY.0, to_key_code(k).0, 1));
        }
        for &k in prefix.iter().rev() {
            prefix_ups.push(InputEvent::new(EventType::KEY.0, to_key_code(k).0, 0));
        }
        let trigger_mask = modifier_bit(last[0]);
        let trigger_code = to_key_code(last[0]).0;
        let all_mask = mod_mask | trigger_mask;

        // Latch modifiers in their own SYN_REPORT before pressing the trigger key so
        // Wayland compositors (Mutter/KWin) and XKB never race Super/Ctrl/Alt with the trigger.
        self.held_modifiers |= all_mask;
        if let Err(err) = self.emit_rel(&prefix_downs) {
            self.release_all();
            return Err(err);
        }
        thread::sleep(Duration::from_millis(6));

        if let Err(err) = self.emit_rel(&[InputEvent::new(EventType::KEY.0, trigger_code, 1)]) {
            self.release_all();
            return Err(err);
        }
        thread::sleep(Duration::from_millis(18));

        if let Err(err) = self.emit_rel(&[InputEvent::new(EventType::KEY.0, trigger_code, 0)]) {
            self.release_all();
            return Err(err);
        }
        self.held_modifiers &= !trigger_mask;
        thread::sleep(Duration::from_millis(6));

        let res = self.emit_rel(&prefix_ups);
        if res.is_ok() {
            self.held_modifiers &= !mod_mask;
        } else {
            self.release_all();
        }
        res
    }

    fn zoom_wheel(&mut self, delta_hi_res: i32) -> Result<(), PlatformError> {
        if delta_hi_res == 0 {
            return Ok(());
        }
        if (self.held_modifiers & MOD_CTRL_BIT) != 0 {
            return self.emit_zoom_wheel_only(delta_hi_res);
        }
        self.held_modifiers |= MOD_CTRL_BIT;
        self.emit_rel(&[InputEvent::new(
            EventType::KEY.0,
            KeyCode::KEY_LEFTCTRL.0,
            1,
        )])?;
        thread::sleep(Duration::from_millis(4));
        self.emit_zoom_wheel_only(delta_hi_res)?;
        thread::sleep(Duration::from_millis(4));
        let res = self.emit_rel(&[InputEvent::new(
            EventType::KEY.0,
            KeyCode::KEY_LEFTCTRL.0,
            0,
        )]);
        if res.is_ok() {
            self.held_modifiers &= !MOD_CTRL_BIT;
        }
        res
    }

    fn set_zoom_modifier(&mut self, held: bool) -> Result<(), PlatformError> {
        let rel_device = &mut self.rel_device;
        apply_zoom_ctrl_transition(
            &mut self.held_modifiers,
            MOD_CTRL_BIT,
            held,
            |down| {
                let events = [InputEvent::new(
                    EventType::KEY.0,
                    KeyCode::KEY_LEFTCTRL.0,
                    i32::from(down),
                )];
                rel_device
                    .emit(&events)
                    .map_err(|err| PlatformError::InputSend(err.to_string()))
            },
            || thread::sleep(Duration::from_millis(4)),
        )
    }

    fn release_all(&mut self) {
        let mut events = [InputEvent::new(0, 0, 0); 7];
        let mut count = 0usize;

        for (bit, btn) in [
            (BTN_LEFT_BIT, KeyCode::BTN_LEFT),
            (BTN_RIGHT_BIT, KeyCode::BTN_RIGHT),
            (BTN_MIDDLE_BIT, KeyCode::BTN_MIDDLE),
        ] {
            if (self.pressed_buttons & bit) != 0 {
                events[count] = InputEvent::new(EventType::KEY.0, btn.0, 0);
                count += 1;
            }
        }
        for (bit, code) in [
            (MOD_META_BIT, KeyCode::KEY_LEFTMETA),
            (MOD_CTRL_BIT, KeyCode::KEY_LEFTCTRL),
            (MOD_ALT_BIT, KeyCode::KEY_LEFTALT),
            (MOD_SHIFT_BIT, KeyCode::KEY_LEFTSHIFT),
        ] {
            if (self.held_modifiers & bit) != 0 {
                events[count] = InputEvent::new(EventType::KEY.0, code.0, 0);
                count += 1;
            }
        }

        self.pressed_buttons = 0;
        self.held_modifiers = 0;
        self.wheel_acc.reset();
        let _ = self.emit_rel(&events[..count]);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxUinputDiagnostics {
    pub health: UinputHealth,
    pub udev_rule_present: bool,
    pub username: Option<String>,
    pub user_in_input_etc_group: Option<bool>,
    pub process_has_input_gid: Option<bool>,
    pub user_in_video_etc_group: Option<bool>,
    pub process_has_video_gid: Option<bool>,
}

pub fn probe_uinput_health() -> UinputHealth {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/uinput")
    {
        Ok(_) => UinputHealth::Available,
        Err(err) if err.kind() == ErrorKind::PermissionDenied => UinputHealth::PermissionDenied,
        Err(_) => UinputHealth::MissingDevice,
    }
}

#[must_use]
pub fn probe_uinput_diagnostics() -> LinuxUinputDiagnostics {
    let health = probe_uinput_health();
    let udev_rule_present = Path::new(UDEV_RULE_PATH).is_file();
    let username = std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty());
    let group_text = std::fs::read_to_string("/etc/group").ok();
    let status_text = std::fs::read_to_string("/proc/self/status").ok();

    let (
        user_in_input_etc_group,
        process_has_input_gid,
        user_in_video_etc_group,
        process_has_video_gid,
    ) = match (group_text.as_deref(), status_text.as_deref()) {
        (Some(grp), Some(st)) => parse_linux_group_membership(grp, st, username.as_deref()),
        _ => (None, None, None, None),
    };

    LinuxUinputDiagnostics {
        health,
        udev_rule_present,
        username,
        user_in_input_etc_group,
        process_has_input_gid,
        user_in_video_etc_group,
        process_has_video_gid,
    }
}

fn parse_linux_group_membership(
    group_text: &str,
    status_text: &str,
    username: Option<&str>,
) -> (Option<bool>, Option<bool>, Option<bool>, Option<bool>) {
    let proc_gids: Vec<u32> = status_text
        .lines()
        .find_map(|line| line.strip_prefix("Groups:"))
        .map(|rest| {
            rest.split_whitespace()
                .filter_map(|tok| tok.parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();

    let primary_gid: Option<u32> = status_text
        .lines()
        .find_map(|line| line.strip_prefix("Gid:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|tok| tok.parse::<u32>().ok());

    let check_group = |target: &str| -> (Option<bool>, Option<bool>) {
        let Some(line) = group_text
            .lines()
            .find(|l| l.split(':').next() == Some(target))
        else {
            return (None, None);
        };
        let mut parts = line.split(':');
        let _name = parts.next();
        let _pw = parts.next();
        let gid = parts.next().and_then(|g| g.trim().parse::<u32>().ok());
        let members = parts.next().unwrap_or("");
        let in_etc = username.map(|u| members.split(',').any(|m| m.trim() == u));
        let in_proc = gid.map(|g| proc_gids.contains(&g) || primary_gid == Some(g));
        (in_etc, in_proc)
    };

    let (in_input_etc, in_input_proc) = check_group("input");
    let (in_video_etc, in_video_proc) = check_group("video");
    (in_input_etc, in_input_proc, in_video_etc, in_video_proc)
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

fn map_uinput_err(err: std::io::Error) -> PlatformError {
    if err.kind() == ErrorKind::PermissionDenied {
        PlatformError::UinputPermissionDenied
    } else {
        PlatformError::InputInit(err.to_string())
    }
}

fn button_bit(button: MouseButton) -> u8 {
    match button {
        MouseButton::Left => BTN_LEFT_BIT,
        MouseButton::Right => BTN_RIGHT_BIT,
        MouseButton::Middle => BTN_MIDDLE_BIT,
    }
}

fn to_btn_code(button: MouseButton) -> KeyCode {
    match button {
        MouseButton::Left => KeyCode::BTN_LEFT,
        MouseButton::Right => KeyCode::BTN_RIGHT,
        MouseButton::Middle => KeyCode::BTN_MIDDLE,
    }
}

fn to_key_code(key: VirtualKey) -> KeyCode {
    match key {
        VirtualKey::Meta => KeyCode::KEY_LEFTMETA,
        VirtualKey::Ctrl => KeyCode::KEY_LEFTCTRL,
        VirtualKey::Alt => KeyCode::KEY_LEFTALT,
        VirtualKey::Shift => KeyCode::KEY_LEFTSHIFT,
        VirtualKey::Tab => KeyCode::KEY_TAB,
        VirtualKey::Escape => KeyCode::KEY_ESC,
        VirtualKey::Left => KeyCode::KEY_LEFT,
        VirtualKey::Right => KeyCode::KEY_RIGHT,
        VirtualKey::Up => KeyCode::KEY_UP,
        VirtualKey::Down => KeyCode::KEY_DOWN,
        VirtualKey::Equal => KeyCode::KEY_EQUAL,
        VirtualKey::Minus => KeyCode::KEY_MINUS,
        VirtualKey::D => KeyCode::KEY_D,
        VirtualKey::PageUp => KeyCode::KEY_PAGEUP,
        VirtualKey::PageDown => KeyCode::KEY_PAGEDOWN,
        VirtualKey::VolumeUp => KeyCode::KEY_VOLUMEUP,
        VirtualKey::VolumeDown => KeyCode::KEY_VOLUMEDOWN,
        VirtualKey::MediaNext => KeyCode::KEY_NEXTSONG,
        VirtualKey::MediaPrev => KeyCode::KEY_PREVIOUSSONG,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_group_membership_detects_active_and_pending_relogin_states() {
        let group_file = "video:x:39:ollama,joy\ninput:x:104:joy\n";
        let status_active =
            "Name:\tAirbornesis\nGid:\t1000\t1000\t1000\t1000\nGroups:\t39 104 1000\n";
        assert_eq!(
            parse_linux_group_membership(group_file, status_active, Some("joy")),
            (Some(true), Some(true), Some(true), Some(true))
        );

        let status_pending_relogin =
            "Name:\tAirbornesis\nGid:\t1000\t1000\t1000\t1000\nGroups:\t1000\n";
        assert_eq!(
            parse_linux_group_membership(group_file, status_pending_relogin, Some("joy")),
            (Some(true), Some(false), Some(true), Some(false))
        );
    }

    #[test]
    fn linux_modifier_bit_tracks_all_combo_modifiers() {
        assert_eq!(modifier_bit(VirtualKey::Meta), MOD_META_BIT);
        assert_eq!(modifier_bit(VirtualKey::Ctrl), MOD_CTRL_BIT);
        assert_eq!(modifier_bit(VirtualKey::Alt), MOD_ALT_BIT);
        assert_eq!(modifier_bit(VirtualKey::Shift), MOD_SHIFT_BIT);
        assert_eq!(modifier_bit(VirtualKey::PageDown), 0);
    }

    #[test]
    fn linux_zoom_modifier_tracks_ctrl_bit_for_release_all() {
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

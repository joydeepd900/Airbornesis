use std::fs::OpenOptions;
use std::io::ErrorKind;

use airbornesis_core::{MouseButton, VirtualKey};
use evdev::uinput::VirtualDevice;
use evdev::{
    AbsInfo, AbsoluteAxisCode, AttributeSet, EventType, InputEvent, KeyCode, PropType,
    RelativeAxisCode, UinputAbsSetup,
};

use crate::error::PlatformError;
use crate::input::{InputInjector, LegacyWheelAccumulator, UinputHealth, normalized_to_u16};

const BTN_LEFT_BIT: u8 = 1 << 0;
const BTN_RIGHT_BIT: u8 = 1 << 1;
const BTN_MIDDLE_BIT: u8 = 1 << 2;

pub struct LinuxInputInjector {
    rel_device: VirtualDevice,
    abs_device: Option<VirtualDevice>,
    wheel_acc: LegacyWheelAccumulator,
    pressed_buttons: u8,
    ctrl_held: bool,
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
            ctrl_held: false,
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
        let mut events = Vec::with_capacity(keys.len() * 2);
        for &k in keys {
            events.push(InputEvent::new(EventType::KEY.0, to_key_code(k).0, 1));
        }
        for &k in keys.iter().rev() {
            events.push(InputEvent::new(EventType::KEY.0, to_key_code(k).0, 0));
        }
        self.emit_rel(&events)
    }

    fn zoom_wheel(&mut self, delta_hi_res: i32) -> Result<(), PlatformError> {
        if delta_hi_res == 0 {
            return Ok(());
        }
        self.ctrl_held = true;
        let (_, legacy_y) = self.wheel_acc.push(0, delta_hi_res);
        let mut events = Vec::with_capacity(4);
        events.push(InputEvent::new(
            EventType::KEY.0,
            KeyCode::KEY_LEFTCTRL.0,
            1,
        ));
        events.push(InputEvent::new(
            EventType::RELATIVE.0,
            RelativeAxisCode::REL_WHEEL_HI_RES.0,
            delta_hi_res,
        ));
        if legacy_y != 0 {
            events.push(InputEvent::new(
                EventType::RELATIVE.0,
                RelativeAxisCode::REL_WHEEL.0,
                legacy_y,
            ));
        }
        events.push(InputEvent::new(
            EventType::KEY.0,
            KeyCode::KEY_LEFTCTRL.0,
            0,
        ));
        let res = self.emit_rel(&events);
        self.ctrl_held = false;
        res
    }

    fn release_all(&mut self) {
        let mut events = [InputEvent::new(0, 0, 0); 4];
        let mut count = 0usize;

        if (self.pressed_buttons & BTN_LEFT_BIT) != 0 {
            events[count] = InputEvent::new(EventType::KEY.0, KeyCode::BTN_LEFT.0, 0);
            count += 1;
        }
        if (self.pressed_buttons & BTN_RIGHT_BIT) != 0 {
            events[count] = InputEvent::new(EventType::KEY.0, KeyCode::BTN_RIGHT.0, 0);
            count += 1;
        }
        if (self.pressed_buttons & BTN_MIDDLE_BIT) != 0 {
            events[count] = InputEvent::new(EventType::KEY.0, KeyCode::BTN_MIDDLE.0, 0);
            count += 1;
        }
        if self.ctrl_held {
            events[count] = InputEvent::new(EventType::KEY.0, KeyCode::KEY_LEFTCTRL.0, 0);
            count += 1;
        }

        self.pressed_buttons = 0;
        self.ctrl_held = false;
        self.wheel_acc.reset();
        let _ = self.emit_rel(&events[..count]);
    }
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

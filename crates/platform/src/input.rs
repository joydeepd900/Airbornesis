use airbornesis_core::{ActionEvent, MouseButton, SystemShortcut, VirtualKey};

use crate::error::PlatformError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UinputHealth {
    Available,
    PermissionDenied,
    MissingDevice,
    NotApplicable,
}

pub trait InputInjector: Send {
    fn move_relative(&mut self, dx: i32, dy: i32) -> Result<(), PlatformError>;
    fn move_absolute(&mut self, nx: f32, ny: f32) -> Result<(), PlatformError>;
    fn mouse_button(&mut self, button: MouseButton, pressed: bool) -> Result<(), PlatformError>;
    fn scroll(&mut self, dx_hi_res: i32, dy_hi_res: i32) -> Result<(), PlatformError>;
    fn key_combo(&mut self, keys: &[VirtualKey]) -> Result<(), PlatformError>;
    fn zoom_wheel(&mut self, delta_hi_res: i32) -> Result<(), PlatformError>;
    fn release_all(&mut self);
}

#[must_use]
pub fn normalized_to_u16(norm: f32) -> u16 {
    if !norm.is_finite() {
        return 0;
    }
    (norm.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[must_use]
pub fn shortcut_keys(shortcut: SystemShortcut, is_linux: bool) -> &'static [VirtualKey] {
    match shortcut {
        SystemShortcut::DesktopNext => &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Right],
        SystemShortcut::DesktopPrev => &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Left],
        SystemShortcut::AltTabNext => &[VirtualKey::Alt, VirtualKey::Tab],
        SystemShortcut::AltTabPrev => &[VirtualKey::Alt, VirtualKey::Shift, VirtualKey::Tab],
        SystemShortcut::TaskOverview => {
            if is_linux {
                &[VirtualKey::Meta]
            } else {
                &[VirtualKey::Meta, VirtualKey::Tab]
            }
        }
        SystemShortcut::ShowDesktop => &[VirtualKey::Meta, VirtualKey::D],
        SystemShortcut::WindowMaximize => &[VirtualKey::Meta, VirtualKey::Up],
        SystemShortcut::WindowRestoreMinimize => &[VirtualKey::Meta, VirtualKey::Down],
        SystemShortcut::MediaNext => &[VirtualKey::MediaNext],
        SystemShortcut::MediaPrev => &[VirtualKey::MediaPrev],
        SystemShortcut::VolumeUp => &[VirtualKey::VolumeUp],
        SystemShortcut::VolumeDown => &[VirtualKey::VolumeDown],
    }
}

/// Accumulates hi-res scroll units (`120` = 1 legacy detent) and emits discrete
/// whole notches whenever `±120` is crossed.
#[derive(Debug, Clone, Copy, Default)]
pub struct LegacyWheelAccumulator {
    rem_x: i32,
    rem_y: i32,
}

impl LegacyWheelAccumulator {
    #[must_use]
    pub fn push(&mut self, dx_hi_res: i32, dy_hi_res: i32) -> (i32, i32) {
        self.rem_x = self.rem_x.saturating_add(dx_hi_res);
        self.rem_y = self.rem_y.saturating_add(dy_hi_res);
        let ticks_x = self.rem_x / 120;
        let ticks_y = self.rem_y / 120;
        self.rem_x -= ticks_x * 120;
        self.rem_y -= ticks_y * 120;
        (ticks_x, ticks_y)
    }

    pub fn reset(&mut self) {
        self.rem_x = 0;
        self.rem_y = 0;
    }
}

pub fn dispatch_actions(
    injector: &mut dyn InputInjector,
    actions: &[ActionEvent],
) -> Result<(), PlatformError> {
    for &action in actions {
        match action {
            ActionEvent::MoveRelative { dx, dy } => injector.move_relative(dx, dy)?,
            ActionEvent::MoveAbsolute { nx, ny } => injector.move_absolute(nx, ny)?,
            ActionEvent::MouseDown(btn) => injector.mouse_button(btn, true)?,
            ActionEvent::MouseUp(btn) => injector.mouse_button(btn, false)?,
            ActionEvent::Scroll {
                dx_hi_res,
                dy_hi_res,
            } => injector.scroll(dx_hi_res, dy_hi_res)?,
            ActionEvent::ZoomWheel { delta_hi_res } => injector.zoom_wheel(delta_hi_res)?,
            ActionEvent::KeyCombo { keys, len } => {
                let n = (len as usize).min(keys.len());
                injector.key_combo(&keys[..n])?;
            }
            ActionEvent::Shortcut(shortcut) => {
                let keys = shortcut_keys(shortcut, cfg!(target_os = "linux"));
                injector.key_combo(keys)?;
            }
            ActionEvent::ReleaseAll => injector.release_all(),
        }
    }
    Ok(())
}

pub fn create_input_injector() -> Result<Box<dyn InputInjector>, PlatformError> {
    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(crate::windows_input::WindowsInputInjector::new()))
    }
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(crate::linux_input::LinuxInputInjector::new()?))
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        Err(PlatformError::UnsupportedPlatform(
            "Airbornesis OS input injection supports Windows 11 and Linux".to_string(),
        ))
    }
}

#[must_use]
pub fn check_uinput_health() -> UinputHealth {
    #[cfg(target_os = "linux")]
    {
        crate::linux_input::probe_uinput_health()
    }
    #[cfg(not(target_os = "linux"))]
    {
        UinputHealth::NotApplicable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct SpyInjector {
        calls: Vec<String>,
    }

    impl InputInjector for SpyInjector {
        fn move_relative(&mut self, dx: i32, dy: i32) -> Result<(), PlatformError> {
            self.calls.push(format!("rel({dx},{dy})"));
            Ok(())
        }
        fn move_absolute(&mut self, nx: f32, ny: f32) -> Result<(), PlatformError> {
            self.calls.push(format!("abs({nx:.2},{ny:.2})"));
            Ok(())
        }
        fn mouse_button(
            &mut self,
            button: MouseButton,
            pressed: bool,
        ) -> Result<(), PlatformError> {
            self.calls.push(format!("btn({button:?},{pressed})"));
            Ok(())
        }
        fn scroll(&mut self, dx_hi_res: i32, dy_hi_res: i32) -> Result<(), PlatformError> {
            self.calls.push(format!("scroll({dx_hi_res},{dy_hi_res})"));
            Ok(())
        }
        fn key_combo(&mut self, keys: &[VirtualKey]) -> Result<(), PlatformError> {
            self.calls.push(format!("keys({keys:?})"));
            Ok(())
        }
        fn zoom_wheel(&mut self, delta_hi_res: i32) -> Result<(), PlatformError> {
            self.calls.push(format!("zoom({delta_hi_res})"));
            Ok(())
        }
        fn release_all(&mut self) {
            self.calls.push("release_all".to_string());
        }
    }

    #[test]
    fn legacy_wheel_accumulator_emits_detent_every_120_units() {
        let mut acc = LegacyWheelAccumulator::default();
        assert_eq!(acc.push(0, -60), (0, 0));
        assert_eq!(acc.push(0, -60), (0, -1));
        assert_eq!(acc.push(180, 200), (1, 1));
        assert_eq!(acc.push(60, 40), (1, 1));
    }

    #[test]
    fn normalized_to_u16_clamps_and_scales_full_range() {
        assert_eq!(normalized_to_u16(-0.5), 0);
        assert_eq!(normalized_to_u16(0.0), 0);
        assert_eq!(normalized_to_u16(1.0), 65535);
        assert_eq!(normalized_to_u16(1.5), 65535);
        assert_eq!(normalized_to_u16(f32::NAN), 0);
    }

    #[test]
    fn dispatch_actions_forwards_sequence_and_release_all() {
        let mut spy = SpyInjector::default();
        let batch = [
            ActionEvent::MoveRelative { dx: 10, dy: -5 },
            ActionEvent::MouseDown(MouseButton::Left),
            ActionEvent::ZoomWheel { delta_hi_res: 45 },
            ActionEvent::Shortcut(SystemShortcut::TaskOverview),
            ActionEvent::ReleaseAll,
        ];
        dispatch_actions(&mut spy, &batch).expect("dispatch");
        assert_eq!(spy.calls.len(), 5);
        assert_eq!(spy.calls[0], "rel(10,-5)");
        assert_eq!(spy.calls[1], "btn(Left,true)");
        assert_eq!(spy.calls[2], "zoom(45)");
        assert_eq!(spy.calls[4], "release_all");
    }

    #[test]
    fn shortcut_mappings_differentiate_overview_between_windows_and_linux() {
        assert_eq!(
            shortcut_keys(SystemShortcut::TaskOverview, false),
            &[VirtualKey::Meta, VirtualKey::Tab]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::TaskOverview, true),
            &[VirtualKey::Meta]
        );
    }

    #[test]
    fn window_media_volume_shortcuts_map_to_expected_virtual_keys() {
        assert_eq!(
            shortcut_keys(SystemShortcut::WindowMaximize, false),
            &[VirtualKey::Meta, VirtualKey::Up]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::WindowRestoreMinimize, true),
            &[VirtualKey::Meta, VirtualKey::Down]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::MediaNext, false),
            &[VirtualKey::MediaNext]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::MediaPrev, true),
            &[VirtualKey::MediaPrev]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::VolumeUp, false),
            &[VirtualKey::VolumeUp]
        );
        assert_eq!(
            shortcut_keys(SystemShortcut::VolumeDown, true),
            &[VirtualKey::VolumeDown]
        );
    }
}

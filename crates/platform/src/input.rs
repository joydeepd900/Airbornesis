use airbornesis_core::{
    ActionEvent, LinuxWorkspaceShortcut, MouseButton, SystemShortcut, VirtualKey,
};

use crate::error::PlatformError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxDesktopEnv {
    Gnome,
    Cosmic,
    Kde,
    Xfce,
    Cinnamon,
    Mate,
    Hyprland,
    Sway,
    Other,
}

impl LinuxDesktopEnv {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Gnome => "GNOME",
            Self::Cosmic => "COSMIC",
            Self::Kde => "KDE Plasma",
            Self::Xfce => "XFCE",
            Self::Cinnamon => "Cinnamon",
            Self::Mate => "MATE",
            Self::Hyprland => "Hyprland",
            Self::Sway => "Sway",
            Self::Other => "Linux Desktop",
        }
    }
}

#[must_use]
pub fn parse_linux_desktop_env(
    xdg_current_desktop: Option<&str>,
    desktop_session: Option<&str>,
) -> LinuxDesktopEnv {
    for raw in [xdg_current_desktop, desktop_session].into_iter().flatten() {
        for token in raw.split(':') {
            let t = token.trim().to_ascii_lowercase();
            if t.is_empty() {
                continue;
            }
            if t.contains("cosmic") {
                return LinuxDesktopEnv::Cosmic;
            }
            if matches!(
                t.as_str(),
                "gnome" | "ubuntu" | "unity" | "budgie" | "pantheon" | "zorin"
            ) || t.contains("gnome")
            {
                return LinuxDesktopEnv::Gnome;
            }
            if t == "kde" || t.contains("plasma") {
                return LinuxDesktopEnv::Kde;
            }
            if t.contains("xfce") {
                return LinuxDesktopEnv::Xfce;
            }
            if t.contains("cinnamon") {
                return LinuxDesktopEnv::Cinnamon;
            }
            if t == "mate" {
                return LinuxDesktopEnv::Mate;
            }
            if t.contains("hyprland") {
                return LinuxDesktopEnv::Hyprland;
            }
            if t == "sway" {
                return LinuxDesktopEnv::Sway;
            }
        }
    }
    LinuxDesktopEnv::Other
}

#[must_use]
pub fn detect_linux_desktop_env() -> LinuxDesktopEnv {
    let xdg = std::env::var("XDG_CURRENT_DESKTOP").ok();
    let session = std::env::var("DESKTOP_SESSION").ok();
    parse_linux_desktop_env(xdg.as_deref(), session.as_deref())
}

#[must_use]
pub const fn resolve_linux_workspace_shortcut(
    pref: LinuxWorkspaceShortcut,
    desktop: LinuxDesktopEnv,
) -> LinuxWorkspaceShortcut {
    match pref {
        LinuxWorkspaceShortcut::Auto => match desktop {
            LinuxDesktopEnv::Cosmic => LinuxWorkspaceShortcut::SuperCtrlUpDown,
            LinuxDesktopEnv::Gnome
            | LinuxDesktopEnv::Kde
            | LinuxDesktopEnv::Xfce
            | LinuxDesktopEnv::Cinnamon
            | LinuxDesktopEnv::Mate
            | LinuxDesktopEnv::Hyprland
            | LinuxDesktopEnv::Sway
            | LinuxDesktopEnv::Other => LinuxWorkspaceShortcut::CtrlAltArrows,
        },
        explicit => explicit,
    }
}

#[must_use]
pub const fn linux_workspace_shortcut_keys_label(resolved: LinuxWorkspaceShortcut) -> &'static str {
    match resolved {
        LinuxWorkspaceShortcut::Auto => "Auto (DE Default)",
        LinuxWorkspaceShortcut::SuperPageUpDown => "Super + PageUp / PageDown",
        LinuxWorkspaceShortcut::CtrlAltArrows => "Ctrl + Alt + Left / Right",
        LinuxWorkspaceShortcut::SuperCtrlArrows => "Super + Ctrl + Left / Right",
        LinuxWorkspaceShortcut::SuperAltArrows => "Super + Alt + Left / Right",
        LinuxWorkspaceShortcut::CtrlAltUpDown => "Ctrl + Alt + Up / Down",
        LinuxWorkspaceShortcut::SuperCtrlUpDown => "Super + Ctrl + Up / Down",
        LinuxWorkspaceShortcut::SuperTab => "Super + Tab / Shift+Tab",
    }
}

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
    fn set_zoom_modifier(&mut self, held: bool) -> Result<(), PlatformError>;
    fn release_all(&mut self);
}

pub(crate) fn sync_zoom_ctrl_bit(held_modifiers: &mut u8, ctrl_bit: u8, held: bool) -> bool {
    let currently_held = (*held_modifiers & ctrl_bit) != 0;
    if held == currently_held {
        return false;
    }
    if held {
        *held_modifiers |= ctrl_bit;
    } else {
        *held_modifiers &= !ctrl_bit;
    }
    true
}

pub(crate) fn apply_zoom_ctrl_transition(
    held_modifiers: &mut u8,
    ctrl_bit: u8,
    held: bool,
    emit: impl FnOnce(bool) -> Result<(), PlatformError>,
    settle: impl FnOnce(),
) -> Result<(), PlatformError> {
    if !sync_zoom_ctrl_bit(held_modifiers, ctrl_bit, held) {
        return Ok(());
    }
    if let Err(err) = emit(held) {
        // Restore prior bit symmetrically: failed press does not mark Ctrl held,
        // while failed release leaves Ctrl marked so `release_all` retries cleanup.
        let _ = sync_zoom_ctrl_bit(held_modifiers, ctrl_bit, !held);
        return Err(err);
    }
    if held {
        settle();
    }
    Ok(())
}

#[must_use]
pub fn normalized_to_u16(norm: f32) -> u16 {
    if !norm.is_finite() {
        return 0;
    }
    (norm.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[must_use]
pub fn shortcut_keys_for(
    shortcut: SystemShortcut,
    is_linux: bool,
    workspace_pref: LinuxWorkspaceShortcut,
    linux_desktop: LinuxDesktopEnv,
) -> &'static [VirtualKey] {
    match shortcut {
        SystemShortcut::DesktopNext => {
            if !is_linux {
                &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Right]
            } else {
                match resolve_linux_workspace_shortcut(workspace_pref, linux_desktop) {
                    LinuxWorkspaceShortcut::SuperPageUpDown => {
                        &[VirtualKey::Meta, VirtualKey::PageDown]
                    }
                    LinuxWorkspaceShortcut::Auto | LinuxWorkspaceShortcut::CtrlAltArrows => {
                        &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Right]
                    }
                    LinuxWorkspaceShortcut::SuperCtrlArrows => {
                        &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Right]
                    }
                    LinuxWorkspaceShortcut::SuperAltArrows => {
                        &[VirtualKey::Meta, VirtualKey::Alt, VirtualKey::Right]
                    }
                    LinuxWorkspaceShortcut::CtrlAltUpDown => {
                        &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Down]
                    }
                    LinuxWorkspaceShortcut::SuperCtrlUpDown => {
                        &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Down]
                    }
                    LinuxWorkspaceShortcut::SuperTab => &[VirtualKey::Meta, VirtualKey::Tab],
                }
            }
        }
        SystemShortcut::DesktopPrev => {
            if !is_linux {
                &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Left]
            } else {
                match resolve_linux_workspace_shortcut(workspace_pref, linux_desktop) {
                    LinuxWorkspaceShortcut::SuperPageUpDown => {
                        &[VirtualKey::Meta, VirtualKey::PageUp]
                    }
                    LinuxWorkspaceShortcut::Auto | LinuxWorkspaceShortcut::CtrlAltArrows => {
                        &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Left]
                    }
                    LinuxWorkspaceShortcut::SuperCtrlArrows => {
                        &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Left]
                    }
                    LinuxWorkspaceShortcut::SuperAltArrows => {
                        &[VirtualKey::Meta, VirtualKey::Alt, VirtualKey::Left]
                    }
                    LinuxWorkspaceShortcut::CtrlAltUpDown => {
                        &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Up]
                    }
                    LinuxWorkspaceShortcut::SuperCtrlUpDown => {
                        &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Up]
                    }
                    LinuxWorkspaceShortcut::SuperTab => {
                        &[VirtualKey::Meta, VirtualKey::Shift, VirtualKey::Tab]
                    }
                }
            }
        }
        SystemShortcut::AltTabNext => {
            if is_linux && linux_desktop == LinuxDesktopEnv::Gnome {
                // GNOME's default Alt+Tab (`switch-applications`) spans all workspaces and can
                // jump to another desktop; Alt+Escape (`cycle-windows`) cycles windows strictly
                // within the current workspace.
                &[VirtualKey::Alt, VirtualKey::Escape]
            } else {
                &[VirtualKey::Alt, VirtualKey::Tab]
            }
        }
        SystemShortcut::AltTabPrev => {
            if is_linux && linux_desktop == LinuxDesktopEnv::Gnome {
                &[VirtualKey::Alt, VirtualKey::Shift, VirtualKey::Escape]
            } else {
                &[VirtualKey::Alt, VirtualKey::Shift, VirtualKey::Tab]
            }
        }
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

#[must_use]
pub fn shortcut_keys(shortcut: SystemShortcut, is_linux: bool) -> &'static [VirtualKey] {
    shortcut_keys_for(
        shortcut,
        is_linux,
        LinuxWorkspaceShortcut::Auto,
        detect_linux_desktop_env(),
    )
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
    dispatch_actions_with_workspace_shortcut(injector, actions, LinuxWorkspaceShortcut::Auto)
}

pub fn dispatch_actions_with_workspace_shortcut(
    injector: &mut dyn InputInjector,
    actions: &[ActionEvent],
    workspace_pref: LinuxWorkspaceShortcut,
) -> Result<(), PlatformError> {
    let linux_desktop = if cfg!(target_os = "linux") {
        detect_linux_desktop_env()
    } else {
        LinuxDesktopEnv::Other
    };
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
            ActionEvent::ZoomModifier(held) => injector.set_zoom_modifier(held)?,
            ActionEvent::KeyCombo { keys, len } => {
                let n = (len as usize).min(keys.len());
                injector.key_combo(&keys[..n])?;
            }
            ActionEvent::Shortcut(shortcut) => {
                let keys = shortcut_keys_for(
                    shortcut,
                    cfg!(target_os = "linux"),
                    workspace_pref,
                    linux_desktop,
                );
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
        fn set_zoom_modifier(&mut self, held: bool) -> Result<(), PlatformError> {
            self.calls.push(format!("zoom_mod({held})"));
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
            ActionEvent::ZoomModifier(true),
            ActionEvent::ZoomWheel { delta_hi_res: 45 },
            ActionEvent::ZoomModifier(false),
            ActionEvent::Shortcut(SystemShortcut::TaskOverview),
            ActionEvent::ReleaseAll,
        ];
        dispatch_actions(&mut spy, &batch).expect("dispatch");
        assert_eq!(spy.calls.len(), 7);
        assert_eq!(spy.calls[0], "rel(10,-5)");
        assert_eq!(spy.calls[1], "btn(Left,true)");
        assert_eq!(spy.calls[2], "zoom_mod(true)");
        assert_eq!(spy.calls[3], "zoom(45)");
        assert_eq!(spy.calls[4], "zoom_mod(false)");
        assert_eq!(spy.calls[6], "release_all");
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

    #[test]
    fn linux_desktop_detection_and_workspace_shortcuts_map_correctly() {
        assert_eq!(
            parse_linux_desktop_env(Some("GNOME"), None),
            LinuxDesktopEnv::Gnome
        );
        assert_eq!(
            parse_linux_desktop_env(Some("ubuntu:GNOME"), None),
            LinuxDesktopEnv::Gnome
        );
        assert_eq!(
            parse_linux_desktop_env(Some("pop:GNOME"), None),
            LinuxDesktopEnv::Gnome
        );
        assert_eq!(
            parse_linux_desktop_env(Some("COSMIC"), None),
            LinuxDesktopEnv::Cosmic
        );
        assert_eq!(
            parse_linux_desktop_env(Some("KDE"), None),
            LinuxDesktopEnv::Kde
        );
        assert_eq!(
            parse_linux_desktop_env(Some("XFCE"), None),
            LinuxDesktopEnv::Xfce
        );
        assert_eq!(
            parse_linux_desktop_env(Some("X-Cinnamon"), None),
            LinuxDesktopEnv::Cinnamon
        );

        // Windows keeps Win+Ctrl+Left/Right regardless of Linux workspace preference.
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopNext,
                false,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Right]
        );

        // GNOME Auto uses Ctrl + Alt + Right/Left for workspaces (avoids Super overlay-key
        // interception under uinput) and Alt + Escape for current-workspace window cycling.
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopNext,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Right]
        );
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopPrev,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Left]
        );
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::AltTabNext,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Alt, VirtualKey::Escape]
        );
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::AltTabPrev,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Alt, VirtualKey::Shift, VirtualKey::Escape]
        );
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::AltTabNext,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Kde
            ),
            &[VirtualKey::Alt, VirtualKey::Tab]
        );

        // XFCE / Cinnamon / KDE Auto defaults to Ctrl + Alt + Left/Right.
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopNext,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Xfce
            ),
            &[VirtualKey::Ctrl, VirtualKey::Alt, VirtualKey::Right]
        );

        // COSMIC Auto defaults to Super + Ctrl + Down/Up.
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopNext,
                true,
                LinuxWorkspaceShortcut::Auto,
                LinuxDesktopEnv::Cosmic
            ),
            &[VirtualKey::Meta, VirtualKey::Ctrl, VirtualKey::Down]
        );

        // Explicit overrides work cleanly on any Linux DE.
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopPrev,
                true,
                LinuxWorkspaceShortcut::SuperAltArrows,
                LinuxDesktopEnv::Gnome
            ),
            &[VirtualKey::Meta, VirtualKey::Alt, VirtualKey::Left]
        );
        assert_eq!(
            shortcut_keys_for(
                SystemShortcut::DesktopPrev,
                true,
                LinuxWorkspaceShortcut::SuperTab,
                LinuxDesktopEnv::Hyprland
            ),
            &[VirtualKey::Meta, VirtualKey::Shift, VirtualKey::Tab]
        );
    }

    #[test]
    fn apply_zoom_ctrl_transition_rolls_back_symmetrically_and_settles_on_latch() {
        let mut held = 0u8;
        const BIT: u8 = 1 << 1;
        let mut settles = 0usize;

        // 1) Failed press rolls bit back to 0 and skips settle.
        let err = apply_zoom_ctrl_transition(
            &mut held,
            BIT,
            true,
            |_| Err(PlatformError::InputSend("fail down".into())),
            || settles += 1,
        );
        assert!(err.is_err());
        assert_eq!(held & BIT, 0);
        assert_eq!(settles, 0);

        // 2) Successful press sets bit and invokes settle once.
        apply_zoom_ctrl_transition(&mut held, BIT, true, |_| Ok(()), || settles += 1)
            .expect("latch succeeds");
        assert_ne!(held & BIT, 0);
        assert_eq!(settles, 1);

        // 3) Duplicate press is idempotent (no settle, no emit).
        apply_zoom_ctrl_transition(
            &mut held,
            BIT,
            true,
            |_| panic!("must not re-emit when already held"),
            || settles += 1,
        )
        .expect("idempotent latch");
        assert_eq!(settles, 1);

        // 4) Failed release rolls bit back to held so release_all() retries cleanup.
        let rel_err = apply_zoom_ctrl_transition(
            &mut held,
            BIT,
            false,
            |_| Err(PlatformError::InputSend("fail up".into())),
            || settles += 1,
        );
        assert!(rel_err.is_err());
        assert_ne!(held & BIT, 0);
        assert_eq!(settles, 1);

        // 5) Successful release clears bit without settling.
        apply_zoom_ctrl_transition(&mut held, BIT, false, |_| Ok(()), || settles += 1)
            .expect("unlatch succeeds");
        assert_eq!(held & BIT, 0);
        assert_eq!(settles, 1);
    }
}

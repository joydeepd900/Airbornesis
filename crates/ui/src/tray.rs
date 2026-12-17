use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use airbornesis_core::{ControlCommand, PointerMode, RuntimeBridge, RuntimeStatus};
use eframe::egui::{self, ViewportCommand};
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton as TrayMouseButton, TrayIcon, TrayIconBuilder, TrayIconEvent};

const APP_ICON_PNG: &[u8] = include_bytes!("../../../assets/icons/app_icon.png");
const ICON_ACTIVE_PNG: &[u8] = include_bytes!("../../../assets/icons/tray_active.png");
const ICON_STANDBY_PNG: &[u8] = include_bytes!("../../../assets/icons/tray_standby.png");
const ICON_PAUSED_PNG: &[u8] = include_bytes!("../../../assets/icons/tray_paused.png");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayVisualState {
    Active,
    Standby,
    Paused,
}

#[derive(Default)]
pub struct TraySignalFlags {
    pub show_dashboard_requested: AtomicBool,
    pub open_wizard_requested: AtomicBool,
    pub toggle_pause_requested: AtomicBool,
    pub set_mode_relative_requested: AtomicBool,
    pub set_mode_absolute_requested: AtomicBool,
    pub quit_requested: AtomicBool,
}

pub struct TrayController {
    tray: TrayIcon,
    status_item: MenuItem,
    mode_rel_item: CheckMenuItem,
    mode_abs_item: CheckMenuItem,
    icon_active: Icon,
    icon_standby: Icon,
    icon_paused: Icon,
    last_visual: TrayVisualState,
    last_mode: PointerMode,
    last_status_text: String,
    pub flags: Arc<TraySignalFlags>,
}

impl TrayController {
    pub fn init(
        egui_ctx: egui::Context,
        bridge: RuntimeBridge,
        initial_mode: PointerMode,
    ) -> Result<Self, String> {
        let icon_active = decode_png_icon(ICON_ACTIVE_PNG)?;
        let icon_standby = decode_png_icon(ICON_STANDBY_PNG)?;
        let icon_paused = decode_png_icon(ICON_PAUSED_PNG)?;

        let status_item = MenuItem::new("Status: Standby", false, None);
        let pause_item = MenuItem::new("Pause / Resume Control (Ctrl+Shift+Alt+A)", true, None);
        let mode_rel_item = CheckMenuItem::new(
            "Mode: Relative Touchpad",
            true,
            initial_mode == PointerMode::Relative,
            None,
        );
        let mode_abs_item = CheckMenuItem::new(
            "Mode: Absolute Box",
            true,
            initial_mode == PointerMode::Absolute,
            None,
        );
        let open_item = MenuItem::new("Open Dashboard...", true, None);
        let calib_item = MenuItem::new("Run Calibration Wizard...", true, None);
        let quit_item = MenuItem::new("Quit Airbornesis", true, None);

        let menu = Menu::new();
        menu.append_items(&[
            &status_item,
            &pause_item,
            &mode_rel_item,
            &mode_abs_item,
            &PredefinedMenuItem::separator(),
            &open_item,
            &calib_item,
            &PredefinedMenuItem::separator(),
            &quit_item,
        ])
        .map_err(|e| format!("failed to populate tray menu: {e}"))?;

        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("Airbornesis — Spatial Hand Controller")
            .with_icon(icon_standby.clone())
            .build()
            .map_err(|e| format!("failed to build system tray icon: {e}"))?;

        let flags = Arc::new(TraySignalFlags::default());

        install_tray_handlers(
            egui_ctx,
            bridge,
            Arc::clone(&flags),
            TrayMenuIds {
                pause: pause_item.id().clone(),
                mode_rel: mode_rel_item.id().clone(),
                mode_abs: mode_abs_item.id().clone(),
                open: open_item.id().clone(),
                calib: calib_item.id().clone(),
                quit: quit_item.id().clone(),
            },
        );

        Ok(Self {
            tray,
            status_item,
            mode_rel_item,
            mode_abs_item,
            icon_active,
            icon_standby,
            icon_paused,
            last_visual: TrayVisualState::Standby,
            last_mode: initial_mode,
            last_status_text: "Status: Standby".to_string(),
            flags,
        })
    }

    pub fn sync_state(&mut self, status: RuntimeStatus, paused: bool, mode: PointerMode, fps: f32) {
        let visual = if paused
            || matches!(
                status,
                RuntimeStatus::Paused
                    | RuntimeStatus::ModelsMissing
                    | RuntimeStatus::VisionError
                    | RuntimeStatus::CameraError
                    | RuntimeStatus::Stopped
            ) {
            TrayVisualState::Paused
        } else if status == RuntimeStatus::Active {
            TrayVisualState::Active
        } else {
            TrayVisualState::Standby
        };

        if visual != self.last_visual {
            let icon = match visual {
                TrayVisualState::Active => &self.icon_active,
                TrayVisualState::Standby => &self.icon_standby,
                TrayVisualState::Paused => &self.icon_paused,
            };
            let _ = self.tray.set_icon(Some(icon.clone()));
            self.last_visual = visual;
        }

        let status_text = match (visual, fps > 1.0) {
            (TrayVisualState::Active, true) => format!("Status: Active ({fps:.0} FPS)"),
            (TrayVisualState::Active, false) => "Status: Active".to_string(),
            (TrayVisualState::Standby, _) => "Status: Standby (Waiting for hand)".to_string(),
            (TrayVisualState::Paused, _) => match status {
                RuntimeStatus::ModelsMissing => "Status: Models Missing".to_string(),
                RuntimeStatus::VisionError => "Status: Vision Error (Paused)".to_string(),
                RuntimeStatus::CameraError => {
                    if paused {
                        "Status: Camera Error (Paused)".to_string()
                    } else {
                        "Status: Camera Reconnecting...".to_string()
                    }
                }
                _ => "Status: Paused".to_string(),
            },
        };
        if status_text != self.last_status_text {
            self.status_item.set_text(&status_text);
            self.last_status_text = status_text;
        }

        if mode != self.last_mode {
            self.mode_rel_item
                .set_checked(mode == PointerMode::Relative);
            self.mode_abs_item
                .set_checked(mode == PointerMode::Absolute);
            self.last_mode = mode;
        }
    }
}

struct TrayMenuIds {
    pause: MenuId,
    mode_rel: MenuId,
    mode_abs: MenuId,
    open: MenuId,
    calib: MenuId,
    quit: MenuId,
}

fn install_tray_handlers(
    egui_ctx: egui::Context,
    bridge: RuntimeBridge,
    flags: Arc<TraySignalFlags>,
    ids: TrayMenuIds,
) {
    let click_ctx = egui_ctx.clone();
    let click_bridge = bridge.clone();
    let click_flags = Arc::clone(&flags);
    TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
        if let TrayIconEvent::Click {
            button: TrayMouseButton::Left,
            ..
        } = event
        {
            click_flags
                .show_dashboard_requested
                .store(true, Ordering::Release);
            click_bridge.set_preview_enabled(true);
            click_ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            click_ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            click_ctx.send_viewport_cmd(ViewportCommand::Focus);
            click_ctx.request_repaint();
        }
    }));

    MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
        if event.id == ids.pause {
            bridge.send(ControlCommand::TogglePaused);
            flags.toggle_pause_requested.store(true, Ordering::Release);
            egui_ctx.request_repaint();
        } else if event.id == ids.mode_rel {
            flags
                .set_mode_relative_requested
                .store(true, Ordering::Release);
            egui_ctx.request_repaint();
        } else if event.id == ids.mode_abs {
            flags
                .set_mode_absolute_requested
                .store(true, Ordering::Release);
            egui_ctx.request_repaint();
        } else if event.id == ids.open {
            flags
                .show_dashboard_requested
                .store(true, Ordering::Release);
            bridge.set_preview_enabled(true);
            egui_ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            egui_ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            egui_ctx.send_viewport_cmd(ViewportCommand::Focus);
            egui_ctx.request_repaint();
        } else if event.id == ids.calib {
            flags
                .show_dashboard_requested
                .store(true, Ordering::Release);
            flags.open_wizard_requested.store(true, Ordering::Release);
            bridge.set_preview_enabled(true);
            egui_ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            egui_ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            egui_ctx.send_viewport_cmd(ViewportCommand::Focus);
            egui_ctx.request_repaint();
        } else if event.id == ids.quit {
            flags.quit_requested.store(true, Ordering::Release);
            bridge.send(ControlCommand::Shutdown);
            egui_ctx.send_viewport_cmd(ViewportCommand::Close);
            egui_ctx.request_repaint();
        }
    })));
}

pub(crate) fn window_icon_data() -> Option<egui::IconData> {
    let (rgba, width, height) = decode_png_rgba(APP_ICON_PNG).ok()?;
    Some(egui::IconData {
        rgba,
        width,
        height,
    })
}

pub(crate) fn decode_png_rgba(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("PNG header error: {e}"))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| "PNG buffer size unavailable".to_string())?;
    let mut buf = vec![0; buf_size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("PNG decode error: {e}"))?;
    let byte_len = info.buffer_size();
    buf.truncate(byte_len);
    Ok((buf, info.width, info.height))
}

fn decode_png_icon(bytes: &[u8]) -> Result<Icon, String> {
    let (rgba, w, h) = decode_png_rgba(bytes)?;
    Icon::from_rgba(rgba, w, h).map_err(|e| format!("failed to build tray icon: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_tray_png_icons_decode_to_32x32_rgba() {
        for &(name, bytes) in &[
            ("active", ICON_ACTIVE_PNG),
            ("standby", ICON_STANDBY_PNG),
            ("paused", ICON_PAUSED_PNG),
        ] {
            let (rgba, w, h) = decode_png_rgba(bytes).expect(name);
            assert_eq!((w, h), (32, 32), "{name} icon must be 32x32");
            assert_eq!(rgba.len(), 32 * 32 * 4, "{name} icon must be RGBA");
            assert!(
                Icon::from_rgba(rgba, w, h).is_ok(),
                "{name} icon must build tray_icon::Icon"
            );
        }

        let win_icon = window_icon_data().expect("window icon must decode");
        assert_eq!((win_icon.width, win_icon.height), (256, 256));
        assert_eq!(win_icon.rgba.len(), 256 * 256 * 4);
    }
}

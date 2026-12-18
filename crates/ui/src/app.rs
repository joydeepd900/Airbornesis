use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use airbornesis_core::{
    AppConfig, ControlCommand, PointerMode, RuntimeBridge, RuntimeStatus, TelemetrySnapshot,
};
use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, Vec2, ViewportCommand};

use crate::calibration::CalibrationWizard;
use crate::preview::PreviewCanvas;
use crate::tabs;
use crate::theme::{
    ACCENT_WHITE, BG_BACKDROP, BG_SURFACE, BORDER_HAIRLINE, BORDER_ROW, CONTROL_FILL,
    CONTROL_HOVER, INK_DARK, TEXT_MUTED, TEXT_PRIMARY, apply_theme, semibold_font, status_color,
};
use crate::tray::TrayController;
use crate::widgets::{icon_button_36, segmented_control, segmented_control_width, status_dot};

const CONFIG_SAVE_DEBOUNCE: Duration = Duration::from_millis(400);
const SIDEBAR_WIDTH: f32 = 148.0;
const SIDEBAR_CONTENT_GAP: f32 = 22.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NavTab {
    #[default]
    Live,
    Pointer,
    Gestures,
    Camera,
    System,
    Guide,
}

pub struct AirbornesisApp {
    config_path: PathBuf,
    config: AppConfig,
    bridge: RuntimeBridge,
    tray: Option<TrayController>,
    active_tab: NavTab,
    preview: PreviewCanvas,
    preview_enabled: bool,
    wizard: CalibrationWizard,
    hidden_to_tray: bool,
    hidden_since: Option<Instant>,
    saw_blur_while_hidden: bool,
    pending_save_at: Option<Instant>,
    header_logo: Option<egui::TextureHandle>,
    pointer_pip_override: Option<bool>,
    camera_pip_override: Option<bool>,
}

impl AirbornesisApp {
    #[must_use]
    pub fn new_headless_for_test(
        config_path: PathBuf,
        config: AppConfig,
        bridge: RuntimeBridge,
    ) -> Self {
        Self {
            config_path,
            config: config.validated(),
            bridge,
            tray: None,
            active_tab: NavTab::Live,
            preview: PreviewCanvas::default(),
            preview_enabled: true,
            wizard: CalibrationWizard::default(),
            hidden_to_tray: false,
            hidden_since: None,
            saw_blur_while_hidden: false,
            pending_save_at: None,
            header_logo: None,
            pointer_pip_override: None,
            camera_pip_override: None,
        }
    }

    pub fn with_tray(
        cc: &eframe::CreationContext<'_>,
        config_path: PathBuf,
        config: AppConfig,
        bridge: RuntimeBridge,
        start_hidden: bool,
    ) -> Self {
        apply_theme(&cc.egui_ctx);
        let tray = match TrayController::init(
            cc.egui_ctx.clone(),
            bridge.clone(),
            config.pointer.mode,
        ) {
            Ok(tray) => Some(tray),
            Err(err) => {
                eprintln!(
                    "Warning: failed to initialize system tray icon ({err}); keeping dashboard visible."
                );
                None
            }
        };
        let hidden_to_tray = start_hidden && tray.is_some();
        if !hidden_to_tray {
            cc.egui_ctx
                .send_viewport_cmd(ViewportCommand::Visible(true));
        }
        let preview_enabled = !hidden_to_tray;
        bridge.set_preview_enabled(preview_enabled);

        Self {
            config_path,
            config: config.validated(),
            bridge,
            tray,
            active_tab: NavTab::Live,
            preview: PreviewCanvas::default(),
            preview_enabled,
            wizard: CalibrationWizard::default(),
            hidden_to_tray,
            hidden_since: hidden_to_tray.then(Instant::now),
            saw_blur_while_hidden: false,
            pending_save_at: None,
            header_logo: None,
            pointer_pip_override: None,
            camera_pip_override: None,
        }
    }

    pub fn set_tab(&mut self, tab: NavTab) {
        self.active_tab = tab;
    }

    #[must_use]
    pub const fn is_hidden_to_tray(&self) -> bool {
        self.hidden_to_tray
    }

    #[cfg(test)]
    pub(crate) fn set_hidden_to_tray_for_test(&mut self, hidden: bool) {
        self.hidden_to_tray = hidden;
        self.hidden_since = hidden.then(|| Instant::now() - Duration::from_secs(1));
        self.saw_blur_while_hidden = hidden;
    }

    pub fn wizard_mut(&mut self) -> &mut CalibrationWizard {
        &mut self.wizard
    }

    pub fn render_dashboard(&mut self, ui: &mut egui::Ui) {
        let telemetry = self.bridge.snapshot();
        self.process_tray_flags(ui.ctx(), &telemetry);

        if let Some(tray) = self.tray.as_mut() {
            tray.sync_state(
                telemetry.status,
                telemetry.paused,
                self.config.pointer.mode,
                telemetry.latency.fps,
            );
        }

        self.flush_debounced_save();

        if self.hidden_to_tray {
            let (is_focused, is_minimized) = ui.input(|i| {
                (
                    i.focused || i.viewport().focused == Some(true),
                    i.viewport().minimized.unwrap_or(false),
                )
            });
            if !is_focused {
                self.saw_blur_while_hidden = true;
            }
            let grace_elapsed = self
                .hidden_since
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(300));
            if is_focused && !is_minimized && (self.saw_blur_while_hidden || grace_elapsed) {
                self.hidden_to_tray = false;
                self.hidden_since = None;
                self.saw_blur_while_hidden = false;
                self.preview_enabled = true;
                self.bridge.set_preview_enabled(true);
            } else {
                return;
            }
        }

        if self.preview_enabled {
            let frame = self.bridge.take_preview();
            self.preview.ingest(ui.ctx(), frame);
        }

        let mut config_changed = false;

        if self.header_logo.is_none()
            && let Some(icon) = crate::tray::window_icon_data()
        {
            let img = egui::ColorImage::from_rgba_unmultiplied(
                [icon.width as usize, icon.height as usize],
                &icon.rgba,
            );
            self.header_logo = Some(ui.ctx().load_texture(
                "airbornesis_header_logo",
                img,
                egui::TextureOptions::LINEAR,
            ));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_BACKDROP).inner_margin(0.0))
            .show(ui, |ui| {
                let total_h = ui.available_height().max(240.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;

                    self.render_docked_sidebar(ui, &telemetry, total_h);
                    ui.add_space(SIDEBAR_CONTENT_GAP);

                    let slot_w = ui.available_width().max(260.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(slot_w, total_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            egui::Frame::NONE
                                .inner_margin(egui::Margin {
                                    left: 0,
                                    right: 16,
                                    top: 12,
                                    bottom: 12,
                                })
                                .show(ui, |ui| {
                                    let content_w = ui.available_width().max(240.0);
                                    ui.set_width(content_w);
                                    config_changed |= self.render_top_control_bar(ui, &telemetry);
                                    ui.add_space(12.0);

                                    match self.active_tab {
                                        NavTab::Live => {
                                            let actions = tabs::live::show(
                                                ui,
                                                &self.config,
                                                &telemetry,
                                                &self.bridge,
                                                &self.preview,
                                                &mut self.preview_enabled,
                                                self.wizard.open,
                                            );
                                            if actions.preview_toggled && !self.preview_enabled {
                                                self.preview.clear();
                                            }
                                        }
                                        _ => {
                                            egui::ScrollArea::vertical()
                                                .auto_shrink([false, false])
                                                .show(ui, |ui| match self.active_tab {
                                                    NavTab::Pointer => {
                                                        config_changed |=
                                                            tabs::pointer::show_with_pip(
                                                                ui,
                                                                &mut self.config,
                                                                &self.preview,
                                                                &telemetry,
                                                                self.preview_enabled,
                                                                &mut self.pointer_pip_override,
                                                            );
                                                    }
                                                    NavTab::Gestures => {
                                                        let mut open_personal_cal = false;
                                                        let mut clear_personal_cal = false;
                                                        config_changed |=
                                                            tabs::gestures::show_with_actions(
                                                                ui,
                                                                &mut self.config,
                                                                &telemetry,
                                                                &mut open_personal_cal,
                                                                &mut clear_personal_cal,
                                                            );
                                                        if open_personal_cal {
                                                            self.wizard
                                                                .open_personal_click_and_enable_sandbox(
                                                                    &self.bridge,
                                                                );
                                                        }
                                                        if clear_personal_cal {
                                                            let prof_path =
                                                                AppConfig::personal_click_profile_path(
                                                                    &self.config_path,
                                                                );
                                                            let _ =
                                                                std::fs::remove_file(prof_path);
                                                            self.bridge.send(
                                                                ControlCommand::ApplyPersonalProfile(
                                                                    None,
                                                                ),
                                                            );
                                                        }
                                                    }
                                                    NavTab::Camera => {
                                                        config_changed |=
                                                            tabs::camera::show_with_pip(
                                                                ui,
                                                                &mut self.config,
                                                                &telemetry,
                                                                &self.bridge,
                                                                &self.preview,
                                                                self.preview_enabled,
                                                                &mut self.camera_pip_override,
                                                            );
                                                    }
                                                    NavTab::System => {
                                                        config_changed |= tabs::system::show(
                                                            ui,
                                                            &mut self.config,
                                                            &telemetry,
                                                            &self.config_path,
                                                        );
                                                    }
                                                    NavTab::Guide => {
                                                        tabs::guide::show(
                                                            ui,
                                                            &self.config,
                                                            &telemetry,
                                                        );
                                                    }
                                                    NavTab::Live => {}
                                                });
                                        }
                                    }
                                });
                        },
                    );
                });
            });

        if self.wizard.show(
            ui.ctx(),
            &telemetry,
            &mut self.config,
            &self.config_path,
            &self.bridge,
        ) {
            config_changed = true;
        }

        if config_changed {
            self.apply_config_change();
        }
    }

    fn render_docked_sidebar(
        &mut self,
        ui: &mut egui::Ui,
        telemetry: &TelemetrySnapshot,
        sidebar_height: f32,
    ) {
        let (slot_rect, _) =
            ui.allocate_exact_size(egui::vec2(SIDEBAR_WIDTH, sidebar_height), Sense::hover());
        let body_rect = paint_left_docked_sidebar(&ui.painter_at(slot_rect), slot_rect);

        let inner_rect = body_rect.shrink2(egui::vec2(10.0, 14.0));
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(inner_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
            |ui| {
                ui.set_width(inner_rect.width());
                ui.spacing_mut().item_spacing.y = 4.0;

                // Brand header row
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    if let Some(logo) = &self.header_logo {
                        ui.add(
                            egui::Image::new(logo)
                                .fit_to_exact_size(egui::vec2(24.0, 24.0))
                                .corner_radius(CornerRadius::same(6)),
                        );
                    } else {
                        let (r, _) = ui.allocate_exact_size(egui::vec2(24.0, 24.0), Sense::hover());
                        ui.painter()
                            .circle_stroke(r.center(), 8.5, Stroke::new(1.8, ACCENT_WHITE));
                    }
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("Airbornesis")
                            .font(semibold_font(13.5))
                            .color(TEXT_PRIMARY),
                    );
                });

                ui.add_space(8.0);
                sidebar_divider(ui);
                ui.add_space(6.0);

                for &(tab, label, tooltip) in &[
                    (NavTab::Live, "Live", "Live tracking preview & HUD"),
                    (NavTab::Pointer, "Pointer", "Pointer & Feel settings"),
                    (
                        NavTab::Gestures,
                        "Gestures",
                        "Clicks, scroll, zoom & swipes",
                    ),
                    (NavTab::Camera, "Camera", "Camera & Compute settings"),
                    (NavTab::System, "System", "Diagnostics, startup & config"),
                    (
                        NavTab::Guide,
                        "User Guide",
                        "Animated hand gesture illustrations",
                    ),
                ] {
                    let selected = self.active_tab == tab;
                    if sidebar_nav_row(ui, tab, label, tooltip, selected).clicked() {
                        self.active_tab = tab;
                    }
                }

                // Pinned bottom: Calibrate Wizard + live status dot row
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.set_width(inner_rect.width());
                    ui.add_space(2.0);
                    let dot_col = status_color(telemetry.status);
                    let status_txt = sidebar_status_text(telemetry);
                    let tip = format!(
                        "{} ({:.1} ms · {:.0} FPS)",
                        telemetry.tracking_mode_label,
                        telemetry.latency.total_ms,
                        telemetry.latency.fps
                    );
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        status_dot(ui, dot_col);
                        ui.add_space(2.0);
                        ui.label(egui::RichText::new(status_txt).size(11.5).color(TEXT_MUTED));
                    })
                    .response
                    .on_hover_text(tip);

                    ui.add_space(6.0);
                    if sidebar_calibrate_row(ui, self.wizard.open).clicked() {
                        if self.wizard.open {
                            self.wizard.close_and_disable_sandbox(&self.bridge);
                        } else {
                            self.wizard.open_and_enable_sandbox(&self.bridge);
                        }
                    }

                    ui.add_space(6.0);
                    sidebar_divider(ui);
                });
            },
        );
    }

    fn render_top_control_bar(&mut self, ui: &mut egui::Ui, telemetry: &TelemetrySnapshot) -> bool {
        let mut config_changed = false;
        let bar_w = ui.available_width().max(240.0);
        let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 36.0), Sense::hover());

        // Center capsule: Relative | Absolute
        let cap_w = segmented_control_width(ui, &["Relative", "Absolute"]);
        let center_rect = Rect::from_center_size(bar_rect.center(), egui::vec2(cap_w, 36.0));
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(center_rect)
                .layout(egui::Layout::top_down(egui::Align::Center)),
            |ui| {
                config_changed |= segmented_control(
                    ui,
                    &mut self.config.pointer.mode,
                    &[
                        (PointerMode::Relative, "Relative"),
                        (PointerMode::Absolute, "Absolute"),
                    ],
                );
            },
        );

        // Top-right 36 px circular icon button: Pause / Resume
        let right_rect = Rect::from_min_max(
            Pos2::new(
                (bar_rect.right() - 40.0).max(bar_rect.left()),
                bar_rect.top(),
            ),
            bar_rect.right_bottom(),
        );
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(right_rect)
                .layout(egui::Layout::right_to_left(egui::Align::Center)),
            |ui| {
                let pause_tip = if telemetry.paused {
                    "Resume Spatial Control (Ctrl+Shift+Alt+A)"
                } else {
                    "Pause Spatial Control (Ctrl+Shift+Alt+A)"
                };
                if icon_button_36(ui, pause_tip, false, |painter, rect, col| {
                    draw_pause_or_play_icon(painter, rect, telemetry.paused, col);
                })
                .clicked()
                {
                    self.bridge
                        .send(ControlCommand::SetPaused(!telemetry.paused));
                }
            },
        );

        config_changed
    }

    fn process_tray_flags(&mut self, ctx: &egui::Context, telemetry: &TelemetrySnapshot) {
        let Some(flags) = self.tray.as_ref().map(|t| Arc::clone(&t.flags)) else {
            return;
        };

        if flags.show_dashboard_requested.swap(false, Ordering::AcqRel) {
            self.hidden_to_tray = false;
            self.hidden_since = None;
            self.saw_blur_while_hidden = false;
            self.preview_enabled = true;
            self.bridge.set_preview_enabled(true);
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
        }
        if flags.open_wizard_requested.swap(false, Ordering::AcqRel) {
            self.hidden_to_tray = false;
            self.hidden_since = None;
            self.saw_blur_while_hidden = false;
            self.preview_enabled = true;
            self.bridge.set_preview_enabled(true);
            self.wizard.open_and_enable_sandbox(&self.bridge);
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
        }
        if flags
            .set_mode_relative_requested
            .swap(false, Ordering::AcqRel)
        {
            self.config.pointer.mode = PointerMode::Relative;
            self.apply_config_change();
        }
        if flags
            .set_mode_absolute_requested
            .swap(false, Ordering::AcqRel)
        {
            self.config.pointer.mode = PointerMode::Absolute;
            self.apply_config_change();
        }
        if flags.quit_requested.load(Ordering::Acquire) {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        let _ = telemetry;
    }

    fn apply_config_change(&mut self) {
        self.config.validate();
        self.bridge
            .send(ControlCommand::ApplyConfig(Box::new(self.config.clone())));
        self.pending_save_at = Some(Instant::now() + CONFIG_SAVE_DEBOUNCE);
    }

    fn flush_debounced_save(&mut self) {
        if let Some(when) = self.pending_save_at
            && Instant::now() >= when
        {
            self.pending_save_at = None;
            let _ = self.config.save_atomic(&self.config_path);
        }
    }
}

/// Paints a left-edge docked sidebar whose attached top & bottom intersections curve
/// concavely into the left window edge while keeping convex rounded corners facing the page.
fn paint_left_docked_sidebar(painter: &egui::Painter, slot_rect: Rect) -> Rect {
    let ear_r = 16.0_f32.min((slot_rect.height() * 0.12).max(4.0));
    let outer_r = 18.0_f32;
    let x0 = slot_rect.left();
    let x1 = slot_rect.right();
    let y0 = slot_rect.top() + ear_r + 2.0;
    let y1 = slot_rect.bottom() - ear_r - 2.0;
    let body_rect = Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1, y1));

    painter.rect_filled(
        body_rect,
        CornerRadius {
            nw: 0,
            sw: 0,
            ne: outer_r.round() as u8,
            se: outer_r.round() as u8,
        },
        BG_SURFACE,
    );

    const ARC_STEPS: usize = 12;
    let mut top_ear = Vec::with_capacity(ARC_STEPS + 1);
    let c_top = Pos2::new(x0 + ear_r, y0 - ear_r);
    for i in 0..=ARC_STEPS {
        let t = i as f32 / ARC_STEPS as f32;
        let theta = std::f32::consts::PI - t * std::f32::consts::FRAC_PI_2;
        top_ear.push(Pos2::new(
            c_top.x + ear_r * theta.cos(),
            c_top.y + ear_r * theta.sin(),
        ));
    }
    add_concave_ear_mesh(painter, Pos2::new(x0, y0 + 0.5), &top_ear);

    let mut bot_ear = Vec::with_capacity(ARC_STEPS + 1);
    let c_bot = Pos2::new(x0 + ear_r, y1 + ear_r);
    for i in 0..=ARC_STEPS {
        let t = i as f32 / ARC_STEPS as f32;
        let theta = 1.5 * std::f32::consts::PI - t * std::f32::consts::FRAC_PI_2;
        bot_ear.push(Pos2::new(
            c_bot.x + ear_r * theta.cos(),
            c_bot.y + ear_r * theta.sin(),
        ));
    }
    add_concave_ear_mesh(painter, Pos2::new(x0, y1 - 0.5), &bot_ear);

    // Outer hairline border tracing top-left ear -> top-right -> bottom-right -> bottom-left ear
    let mut stroke_pts = Vec::with_capacity(ARC_STEPS * 4 + 6);
    stroke_pts.extend_from_slice(&top_ear);

    let tr_center = Pos2::new(x1 - outer_r, y0 + outer_r);
    for i in 0..=ARC_STEPS {
        let t = i as f32 / ARC_STEPS as f32;
        let theta = -std::f32::consts::FRAC_PI_2 + t * std::f32::consts::FRAC_PI_2;
        stroke_pts.push(Pos2::new(
            tr_center.x + outer_r * theta.cos(),
            tr_center.y + outer_r * theta.sin(),
        ));
    }

    let br_center = Pos2::new(x1 - outer_r, y1 - outer_r);
    for i in 0..=ARC_STEPS {
        let t = i as f32 / ARC_STEPS as f32;
        let theta = t * std::f32::consts::FRAC_PI_2;
        stroke_pts.push(Pos2::new(
            br_center.x + outer_r * theta.cos(),
            br_center.y + outer_r * theta.sin(),
        ));
    }

    stroke_pts.extend_from_slice(&bot_ear);
    painter.add(egui::Shape::line(
        stroke_pts,
        Stroke::new(1.0, BORDER_HAIRLINE),
    ));

    body_rect
}

fn add_concave_ear_mesh(painter: &egui::Painter, pivot: Pos2, arc_pts: &[Pos2]) {
    if arc_pts.len() < 2 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(pivot, BG_SURFACE);
    for &p in arc_pts {
        mesh.colored_vertex(p, BG_SURFACE);
    }
    for i in 1..arc_pts.len() as u32 {
        mesh.add_triangle(0, i, i + 1);
    }
    painter.add(egui::Shape::mesh(mesh));
}

fn sidebar_divider(ui: &mut egui::Ui) {
    let w = ui.available_width().max(40.0);
    let (r, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), Sense::hover());
    if ui.is_rect_visible(r) {
        ui.painter().line_segment(
            [
                Pos2::new(r.left() + 4.0, r.center().y),
                Pos2::new(r.right() - 4.0, r.center().y),
            ],
            Stroke::new(1.0, BORDER_ROW),
        );
    }
}

fn sidebar_nav_row(
    ui: &mut egui::Ui,
    tab: NavTab,
    label: &str,
    tooltip: &str,
    selected: bool,
) -> egui::Response {
    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 36.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let fill = if selected {
            ACCENT_WHITE
        } else if hovered {
            CONTROL_FILL
        } else {
            Color32::TRANSPARENT
        };
        let fg = if selected {
            INK_DARK
        } else if hovered {
            TEXT_PRIMARY
        } else {
            TEXT_MUTED
        };
        ui.painter().rect_filled(rect, CornerRadius::same(10), fill);
        let icon_rect = Rect::from_min_size(
            Pos2::new(rect.left() + 10.0, rect.center().y - 8.0),
            egui::vec2(16.0, 16.0),
        );
        draw_rail_icon(ui.painter(), icon_rect, tab, fg);

        let font = if selected {
            semibold_font(13.0)
        } else {
            egui::FontId::proportional(13.0)
        };
        ui.painter().text(
            Pos2::new(icon_rect.right() + 10.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            font,
            fg,
        );
    }
    resp.on_hover_text(tooltip)
}

fn sidebar_calibrate_row(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 36.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let (fill, stroke, fg) = if active {
            (ACCENT_WHITE, Stroke::NONE, INK_DARK)
        } else if hovered {
            (
                CONTROL_HOVER,
                Stroke::new(1.0, Color32::from_rgb(0x3A, 0x3A, 0x44)),
                TEXT_PRIMARY,
            )
        } else {
            (
                CONTROL_FILL,
                Stroke::new(1.0, BORDER_HAIRLINE),
                TEXT_PRIMARY,
            )
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(10),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        let icon_rect = Rect::from_min_size(
            Pos2::new(rect.left() + 10.0, rect.center().y - 8.0),
            egui::vec2(16.0, 16.0),
        );
        draw_calibrate_icon(ui.painter(), icon_rect, fg);
        ui.painter().text(
            Pos2::new(icon_rect.right() + 10.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            "Calibrate",
            semibold_font(13.0),
            fg,
        );
    }
    resp.on_hover_text("Open 4-Step Calibration Wizard")
}

fn sidebar_status_text(telemetry: &TelemetrySnapshot) -> &'static str {
    match telemetry.status {
        RuntimeStatus::ModelsMissing => "Models Missing",
        RuntimeStatus::VisionError => "Vision Error",
        RuntimeStatus::CameraError => "Camera Error",
        RuntimeStatus::Stopped => "Stopped",
        RuntimeStatus::Paused => "Paused",
        _ if telemetry.paused => "Paused",
        RuntimeStatus::Active => "Tracking",
        RuntimeStatus::Standby | RuntimeStatus::Starting => "Standby",
    }
}

fn draw_rail_icon(painter: &egui::Painter, r: Rect, tab: NavTab, col: Color32) {
    let stroke = Stroke::new(1.6, col);
    let c = r.center();
    match tab {
        NavTab::Live => {
            // Minimal viewfinder brackets + active center dot
            let len = r.width() * 0.28;
            painter.line_segment([r.left_top(), Pos2::new(r.left() + len, r.top())], stroke);
            painter.line_segment([r.left_top(), Pos2::new(r.left(), r.top() + len)], stroke);
            painter.line_segment([r.right_top(), Pos2::new(r.right() - len, r.top())], stroke);
            painter.line_segment([r.right_top(), Pos2::new(r.right(), r.top() + len)], stroke);
            painter.line_segment(
                [r.left_bottom(), Pos2::new(r.left() + len, r.bottom())],
                stroke,
            );
            painter.line_segment(
                [r.left_bottom(), Pos2::new(r.left(), r.bottom() - len)],
                stroke,
            );
            painter.line_segment(
                [r.right_bottom(), Pos2::new(r.right() - len, r.bottom())],
                stroke,
            );
            painter.line_segment(
                [r.right_bottom(), Pos2::new(r.right(), r.bottom() - len)],
                stroke,
            );
            painter.circle_filled(c, 2.6, col);
        }
        NavTab::Pointer => {
            // Crisp minimal cursor arrow outline
            let tip = Pos2::new(r.left() + 3.0, r.top() + 2.0);
            let pts = [
                tip,
                Pos2::new(tip.x, r.bottom() - 2.0),
                Pos2::new(tip.x + 4.5, r.bottom() - 6.0),
                Pos2::new(r.right() - 2.0, r.bottom() - 6.0),
                tip,
            ];
            for pair in pts.windows(2) {
                painter.line_segment([pair[0], pair[1]], stroke);
            }
        }
        NavTab::Gestures => {
            // Concentric pinch target + palm stem
            painter.circle_stroke(Pos2::new(c.x, c.y - 2.0), r.width() * 0.22, stroke);
            painter.circle_stroke(
                Pos2::new(c.x, c.y - 2.0),
                r.width() * 0.42,
                Stroke::new(1.2, col),
            );
            painter.line_segment(
                [Pos2::new(c.x, r.bottom() - 4.0), Pos2::new(c.x, r.bottom())],
                stroke,
            );
        }
        NavTab::Camera => {
            // Minimal camera frame + aperture circle
            let body = r.shrink2(Vec2::new(0.0, 2.5));
            painter.rect_stroke(
                body,
                CornerRadius::same(4),
                stroke,
                egui::StrokeKind::Inside,
            );
            painter.circle_stroke(body.center(), body.height() * 0.26, stroke);
        }
        NavTab::System => {
            // Two minimalist horizontal sliders
            let y1 = r.top() + r.height() * 0.30;
            let y2 = r.top() + r.height() * 0.70;
            painter.line_segment([Pos2::new(r.left(), y1), Pos2::new(r.right(), y1)], stroke);
            painter.line_segment([Pos2::new(r.left(), y2), Pos2::new(r.right(), y2)], stroke);
            painter.circle_filled(Pos2::new(r.left() + r.width() * 0.32, y1), 2.5, col);
            painter.circle_filled(Pos2::new(r.left() + r.width() * 0.68, y2), 2.5, col);
        }
        NavTab::Guide => {
            // Minimal guide page with lines
            let page = r.shrink2(Vec2::new(1.5, 0.5));
            painter.rect_stroke(
                page,
                CornerRadius::same(3),
                stroke,
                egui::StrokeKind::Inside,
            );
            painter.line_segment(
                [
                    Pos2::new(page.left() + 3.5, page.top() + 5.5),
                    Pos2::new(page.right() - 3.5, page.top() + 5.5),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(page.left() + 3.5, page.center().y + 1.0),
                    Pos2::new(page.right() - 5.5, page.center().y + 1.0),
                ],
                stroke,
            );
        }
    }
}

fn draw_calibrate_icon(painter: &egui::Painter, r: Rect, col: Color32) {
    let c = r.center();
    let rad = r.width() * 0.34;
    let stroke = Stroke::new(1.5, col);
    painter.circle_stroke(c, rad, stroke);
    painter.circle_filled(c, 1.8, col);
    let tick = 3.0;
    painter.line_segment(
        [Pos2::new(c.x, r.top()), Pos2::new(c.x, r.top() + tick)],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(c.x, r.bottom() - tick),
            Pos2::new(c.x, r.bottom()),
        ],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(r.left(), c.y), Pos2::new(r.left() + tick, c.y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(r.right() - tick, c.y), Pos2::new(r.right(), c.y)],
        stroke,
    );
}

fn draw_pause_or_play_icon(painter: &egui::Painter, r: Rect, paused: bool, col: Color32) {
    if paused {
        let pts = vec![
            Pos2::new(r.left() + 4.0, r.top() + 2.0),
            Pos2::new(r.right() - 2.0, r.center().y),
            Pos2::new(r.left() + 4.0, r.bottom() - 2.0),
        ];
        painter.add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
    } else {
        let bar_w = 3.0;
        let left_bar = Rect::from_min_max(
            Pos2::new(r.center().x - 5.0, r.top() + 2.5),
            Pos2::new(r.center().x - 5.0 + bar_w, r.bottom() - 2.5),
        );
        let right_bar = Rect::from_min_max(
            Pos2::new(r.center().x + 2.0, r.top() + 2.5),
            Pos2::new(r.center().x + 2.0 + bar_w, r.bottom() - 2.5),
        );
        painter.rect_filled(left_bar, CornerRadius::same(1), col);
        painter.rect_filled(right_bar, CornerRadius::same(1), col);
    }
}

impl eframe::App for AirbornesisApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        self.render_dashboard(ui);

        if !self.hidden_to_tray {
            let interval = if self.preview_enabled || self.active_tab == NavTab::Guide {
                Duration::from_millis(33)
            } else {
                Duration::from_millis(120)
            };
            ctx.request_repaint_after(interval);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if self.pending_save_at.is_some() {
            self.pending_save_at = None;
            let _ = self.config.save_atomic(&self.config_path);
        }
        if self.wizard.open {
            self.wizard.close_and_disable_sandbox(&self.bridge);
        }
        self.tray = None;
        self.bridge.send(ControlCommand::Shutdown);
    }
}

pub fn run_dashboard(
    config_path: PathBuf,
    initial_config: AppConfig,
    bridge: RuntimeBridge,
) -> Result<(), String> {
    let snap = bridge.snapshot();
    let start_hidden = initial_config.general.start_minimized
        && !matches!(
            snap.status,
            RuntimeStatus::ModelsMissing | RuntimeStatus::VisionError
        );

    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([960.0, 640.0])
        .with_min_inner_size([800.0, 540.0])
        .with_title("Airbornesis")
        .with_visible(!start_hidden);
    if let Some(icon) = crate::tray::window_icon_data() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "Airbornesis",
        options,
        Box::new(move |cc| {
            Ok(Box::new(AirbornesisApp::with_tray(
                cc,
                config_path,
                initial_config,
                bridge,
                start_hidden,
            )))
        }),
    )
    .map_err(|e| format!("failed to launch native dashboard: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use airbornesis_core::{GestureState, HandLandmarks, LatencySample, PreviewFrame, Vec3};

    #[test]
    fn dashboard_renders_all_tabs_and_calibration_headlessly_via_egui_run_ui() {
        let mut lm = HandLandmarks {
            confidence: 0.95,
            is_right_hand: true,
            ..HandLandmarks::default()
        };
        lm.points[0] = Vec3::new(0.5, 0.7, 0.0);
        lm.points[5] = Vec3::new(0.45, 0.5, 0.0);
        lm.points[9] = Vec3::new(0.50, 0.5, 0.0);
        lm.points[8] = Vec3::new(0.45, 0.3, 0.0);

        let snap = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            status_detail: "Active (6.4 ms)".to_string(),
            tracking_mode_label: "Tracking".to_string(),
            gesture_state: GestureState::Tracking,
            active_provider: "CPU".to_string(),
            latency: LatencySample {
                capture_ms: 1.5,
                palm_ms: 0.0,
                landmark_ms: 4.5,
                total_ms: 6.0,
                fps: 60.0,
            },
            latency_history_ms: vec![6.0, 6.2, 5.9],
            latest_landmarks: Some(lm),
            touchpad_sync: airbornesis_core::TouchpadSwipeSyncStatus {
                supported: true,
                detected_raw_value: Some(4),
                resolved_horizontal: airbornesis_core::SwipeHorizontalAction::AltTab,
                resolved_vertical: airbornesis_core::SwipeVerticalAction::Overview,
                four_finger_detected_raw_value: Some(2),
                resolved_four_finger_horizontal:
                    airbornesis_core::SwipeHorizontalAction::VirtualDesktop,
                resolved_four_finger_vertical: airbornesis_core::SwipeVerticalAction::Overview,
                unsupported_note: Some("Unsupported: unknown mode fallback".to_string()),
                detail: "3-Finger (4): Unknown mode | 4-Finger (2): Switch desktops".to_string(),
            },
            ..TelemetrySnapshot::default()
        };

        let (bridge, _rx) = RuntimeBridge::new(snap);
        bridge.set_preview_enabled(true);
        bridge.publish_preview(PreviewFrame {
            width: 8,
            height: 6,
            rgb24: vec![120; 8 * 6 * 3],
            landmarks: Some(lm),
            state: GestureState::Tracking,
            mirror_horizontal: true,
            sequence: 1,
        });

        let mut app = AirbornesisApp::new_headless_for_test(
            PathBuf::from("test_config.toml"),
            AppConfig::default(),
            bridge.clone(),
        );

        let ctx = egui::Context::default();
        for (idx, tab) in [
            NavTab::Live,
            NavTab::Pointer,
            NavTab::Gestures,
            NavTab::Camera,
            NavTab::System,
            NavTab::Guide,
        ]
        .into_iter()
        .enumerate()
        {
            app.set_tab(tab);
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                app.render_dashboard(ui);
            });
            assert!(
                !output.shapes.is_empty(),
                "tab {tab:?} produced empty shapes"
            );
            if idx == 0 {
                assert!(
                    !output.textures_delta.set.is_empty(),
                    "live preview must upload camera texture delta"
                );
            }
            output.textures_delta.clear();
        }

        // Verify User Guide animation advances cleanly across frames.
        app.set_tab(NavTab::Guide);
        for t in [0.1_f64, 1.4_f64] {
            let mut guide_out = ctx.run_ui(
                egui::RawInput {
                    time: Some(t),
                    ..Default::default()
                },
                |ui| {
                    app.render_dashboard(ui);
                },
            );
            assert!(
                !guide_out.shapes.is_empty(),
                "animated User Guide frame at t={t} must emit paint shapes"
            );
            guide_out.textures_delta.clear();
        }

        app.wizard_mut().open_and_enable_sandbox(&bridge);
        let mut wizard_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        assert!(!wizard_out.shapes.is_empty());
        wizard_out.textures_delta.clear();
    }

    #[test]
    fn hidden_dashboard_recovers_and_renders_shapes_when_viewport_is_focused() {
        let (bridge, _rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let mut app = AirbornesisApp::new_headless_for_test(
            PathBuf::from("test_config.toml"),
            AppConfig::default(),
            bridge,
        );
        app.set_hidden_to_tray_for_test(true);

        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            focused: true,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            app.render_dashboard(ui);
        });
        out.textures_delta.clear();
        assert!(
            !app.is_hidden_to_tray(),
            "focused viewport must clear hidden_to_tray so the window cannot paint black"
        );
        assert!(
            !out.shapes.is_empty(),
            "recovered visible window must render UI shapes"
        );
    }

    #[test]
    fn gestures_tab_renders_unsupported_touchpad_sync_cleanly() {
        let snap = TelemetrySnapshot {
            touchpad_sync: airbornesis_core::TouchpadSwipeSyncStatus {
                supported: false,
                detail: "Windows Touchpad sync is only available on Windows 11".to_string(),
                ..Default::default()
            },
            ..TelemetrySnapshot::default()
        };
        let (bridge, _rx) = RuntimeBridge::new(snap);
        let mut cfg = AppConfig::default();
        cfg.gestures.sync_touchpad_swipes = false;
        let mut app =
            AirbornesisApp::new_headless_for_test(PathBuf::from("test_config.toml"), cfg, bridge);
        app.set_tab(NavTab::Gestures);

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        out.textures_delta.clear();
        assert!(!out.shapes.is_empty());
    }

    #[test]
    fn pinky_swipe_preview_and_synced_guide_render_cleanly() {
        use airbornesis_core::{SwipeHorizontalAction, SwipeVerticalAction, Vec2};

        let (label, color) =
            crate::theme::gesture_pill_label_and_color(GestureState::PinkySwipeArmed, false);
        assert_eq!(label, "PINKY SWIPE");
        assert_eq!(color, TEXT_PRIMARY);

        let (idx_label, idx_color) =
            crate::theme::gesture_pill_label_and_color(GestureState::IndexSwipeArmed, false);
        assert_eq!(idx_label, "INDEX SWIPE");
        assert_eq!(idx_color, TEXT_PRIMARY);

        let idx_vol_snap = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            gesture_state: GestureState::IndexSwipeArmed,
            swipe_origin: Some(Vec2::new(0.44, 0.42)),
            swipe_volume_active: true,
            ..TelemetrySnapshot::default()
        };
        let (idx_vol_label, idx_vol_color) =
            crate::theme::preview_pill_label_and_color(&idx_vol_snap);
        assert_eq!(idx_vol_label, "INDEX VOL");
        assert_eq!(idx_vol_color, TEXT_PRIMARY);

        let snap = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            gesture_state: GestureState::PinkySwipeArmed,
            swipe_origin: Some(Vec2::new(0.48, 0.52)),
            swipe_volume_active: true,
            touchpad_sync: airbornesis_core::TouchpadSwipeSyncStatus {
                supported: true,
                detail: "3-Finger (3): Change audio | 4-Finger (2): Switch desktops".to_string(),
                resolved_horizontal: SwipeHorizontalAction::MediaTracks,
                resolved_vertical: SwipeVerticalAction::Volume,
                resolved_four_finger_horizontal: SwipeHorizontalAction::VirtualDesktop,
                resolved_four_finger_vertical: SwipeVerticalAction::Overview,
                ..Default::default()
            },
            ..TelemetrySnapshot::default()
        };
        let (vol_label, vol_color) = crate::theme::preview_pill_label_and_color(&snap);
        assert_eq!(vol_label, "PINKY VOL");
        assert_eq!(vol_color, TEXT_PRIMARY);

        let (bridge, _rx) = RuntimeBridge::new(snap);
        let mut swapped_cfg = AppConfig::default();
        swapped_cfg.gestures.swap_swipe_fingers = true;
        let mut app = AirbornesisApp::new_headless_for_test(
            PathBuf::from("test_config.toml"),
            swapped_cfg,
            bridge.clone(),
        );

        let ctx = egui::Context::default();
        app.set_tab(NavTab::Live);
        let mut live_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        live_out.textures_delta.clear();
        assert!(!live_out.shapes.is_empty());

        bridge.update_telemetry(|t| {
            t.gesture_state = GestureState::IndexSwipeArmed;
            t.swipe_origin = Some(Vec2::new(0.46, 0.44));
        });
        let mut index_live_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        index_live_out.textures_delta.clear();
        assert!(!index_live_out.shapes.is_empty());

        app.set_tab(NavTab::Gestures);
        let mut gest_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        gest_out.textures_delta.clear();
        assert!(!gest_out.shapes.is_empty());

        app.set_tab(NavTab::Guide);
        let mut guide_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_dashboard(ui);
        });
        guide_out.textures_delta.clear();
        assert!(!guide_out.shapes.is_empty());
    }

    #[test]
    fn on_exit_dispatches_shutdown_command_and_does_not_hide_to_tray() {
        use eframe::App;

        let (bridge, cmd_rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let mut app = AirbornesisApp::new_headless_for_test(
            PathBuf::from("test_config.toml"),
            AppConfig::default(),
            bridge,
        );
        app.on_exit(None);
        assert!(!app.is_hidden_to_tray());
        let saw_shutdown = cmd_rx
            .try_iter()
            .any(|cmd| matches!(cmd, ControlCommand::Shutdown));
        assert!(saw_shutdown);
    }

    #[test]
    fn minimum_viewport_800x540_renders_floating_rail_and_all_tabs() {
        let default_cfg = AppConfig::default();
        assert_eq!(
            default_cfg.pointer.mode,
            PointerMode::Relative,
            "default tracking mode must be Relative"
        );
        let (bridge, _rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let mut app = AirbornesisApp::new_headless_for_test(
            PathBuf::from("test_config.toml"),
            default_cfg,
            bridge.clone(),
        );
        let ctx = egui::Context::default();
        apply_theme(&ctx);

        let raw_800 = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 540.0))),
            ..Default::default()
        };

        for tab in [
            NavTab::Live,
            NavTab::Pointer,
            NavTab::Gestures,
            NavTab::Camera,
            NavTab::System,
            NavTab::Guide,
        ] {
            app.set_tab(tab);
            let mut out = ctx.run_ui(raw_800.clone(), |ui| {
                app.render_dashboard(ui);
            });
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty(), "tab {tab:?} must render shapes");
            let has_header_text = out.shapes.iter().any(|s| match &s.shape {
                egui::Shape::Text(t) => t.galley.text().contains("NAVIGATION MENU"),
                _ => false,
            });
            assert!(
                !has_header_text,
                "legacy NAVIGATION MENU header must be removed"
            );
        }

        // Verify docked sidebar nav labels, bottom Calibrate row, and curved x=0 dock click work at 800x540.
        app.set_tab(NavTab::Live);
        let mut pointer_pos = Pos2::ZERO;
        let mut calibrate_pos = Pos2::ZERO;
        let mut content_min_x = f32::INFINITY;
        let mut out0 = ctx.run_ui(raw_800.clone(), |ui| {
            app.render_dashboard(ui);
        });
        for s in &out0.shapes {
            if let egui::Shape::Text(t) = &s.shape {
                let txt = t.galley.text();
                if txt == "Pointer" {
                    pointer_pos = Pos2::new(t.pos.x + 8.0, t.pos.y + t.galley.rect.height() * 0.5);
                } else if txt == "Calibrate" {
                    calibrate_pos =
                        Pos2::new(t.pos.x + 8.0, t.pos.y + t.galley.rect.height() * 0.5);
                } else if txt == "Relative" {
                    content_min_x = content_min_x.min(t.pos.x);
                }
            }
        }
        out0.textures_delta.clear();
        assert!(
            pointer_pos.x > 0.0 && pointer_pos.x < SIDEBAR_WIDTH,
            "Pointer label must sit inside left docked sidebar, got {pointer_pos:?}"
        );
        assert!(
            calibrate_pos.x > 0.0 && calibrate_pos.x < SIDEBAR_WIDTH && calibrate_pos.y > 400.0,
            "Calibrate must sit near the bottom of the left sidebar, got {calibrate_pos:?}"
        );
        assert!(
            content_min_x >= SIDEBAR_WIDTH + SIDEBAR_CONTENT_GAP,
            "content must leave >=22 px gap after 148 px sidebar"
        );

        let click_pointer = egui::RawInput {
            screen_rect: raw_800.screen_rect,
            events: vec![
                egui::Event::PointerMoved(pointer_pos),
                egui::Event::PointerButton {
                    pos: pointer_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: pointer_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut out1 = ctx.run_ui(click_pointer, |ui| {
            app.render_dashboard(ui);
        });
        out1.textures_delta.clear();
        assert_eq!(
            app.active_tab,
            NavTab::Pointer,
            "clicking Pointer sidebar item must select Pointer tab"
        );

        // Clicking bottom Calibrate item must open the Calibration Wizard.
        let click_calibrate = egui::RawInput {
            screen_rect: raw_800.screen_rect,
            events: vec![
                egui::Event::PointerMoved(calibrate_pos),
                egui::Event::PointerButton {
                    pos: calibrate_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: calibrate_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut out2 = ctx.run_ui(click_calibrate, |ui| {
            app.render_dashboard(ui);
        });
        out2.textures_delta.clear();
        assert!(
            app.wizard.open,
            "clicking bottom-of-menu Calibrate must open CalibrationWizard"
        );
        app.wizard.close_and_disable_sandbox(&bridge);

        // Verify top Relative | Absolute capsule is horizontally centered over the content area.
        let mut rel_x = None;
        let mut abs_x = None;
        let mut out_top = ctx.run_ui(raw_800, |ui| {
            app.render_dashboard(ui);
        });
        for s in &out_top.shapes {
            if let egui::Shape::Text(t) = &s.shape {
                let txt = t.galley.text();
                if txt == "Relative" {
                    rel_x = Some(t.pos.x + t.galley.rect.width() * 0.5);
                } else if txt == "Absolute" {
                    abs_x = Some(t.pos.x + t.galley.rect.width() * 0.5);
                }
            }
        }
        out_top.textures_delta.clear();
        let capsule_center_x =
            (rel_x.expect("Relative text") + abs_x.expect("Absolute text")) * 0.5;
        // Content area spans x=170..784 (center = 477.0) inside 800 px viewport.
        assert!(
            (capsule_center_x - 477.0).abs() < 24.0,
            "top Relative|Absolute capsule must sit near content center (~477), got {capsule_center_x:.1}"
        );
    }
}

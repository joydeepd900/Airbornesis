use airbornesis_core::{
    AppConfig, ControlCommand, GestureState, RuntimeBridge, RuntimeStatus, TelemetrySnapshot,
};
use eframe::egui::{self, Align2, Color32, CornerRadius, Id, Order, Pos2, Rect, Sense, Stroke};

use crate::preview::PreviewCanvas;
use crate::theme::{
    ACCENT_WHITE, BADGE_BG, BADGE_TEXT, BORDER_ROW, INK_DARK, TEXT_MUTED, TEXT_PRIMARY, mono_font,
    overlay_frame, overlay_shadow, semibold_font, status_color,
};
use crate::widgets::{pill_toggle_switch, status_dot};

pub struct LiveActions {
    pub preview_toggled: bool,
}

const HUD_RIGHT_W: f32 = 196.0;
const PERF_INNER_H: f32 = 74.0;
const PERF_CARD_TOTAL_H: f32 = PERF_INNER_H + 28.0; // overlay_frame inner_margin = 14 * 2
const CTA_CARD_H: f32 = 76.0;

pub fn show(
    ui: &mut egui::Ui,
    config: &AppConfig,
    telemetry: &TelemetrySnapshot,
    bridge: &RuntimeBridge,
    preview: &PreviewCanvas,
    preview_enabled: &mut bool,
    suppress_floating_hud: bool,
) -> LiveActions {
    let mut actions = LiveActions {
        preview_toggled: false,
    };

    let stage_rect = ui.available_rect_before_wrap();
    let stage_rect = Rect::from_min_size(
        stage_rect.min,
        egui::vec2(
            stage_rect.width().max(260.0),
            stage_rect.height().max(220.0),
        ),
    );
    ui.allocate_rect(stage_rect, Sense::hover());
    preview.draw_stage(ui, config, telemetry, stage_rect, *preview_enabled);

    if suppress_floating_hud || stage_rect.width() < 280.0 || stage_rect.height() < 180.0 {
        return actions;
    }

    let left_w = (stage_rect.width() * 0.44).clamp(216.0, 276.0);
    let constrain_bounds = stage_rect.shrink(12.0);

    egui::Area::new(Id::unique("live_hud_left"))
        .order(Order::Middle)
        .pivot(Align2::LEFT_BOTTOM)
        .fixed_pos(Pos2::new(
            stage_rect.left() + 14.0,
            stage_rect.bottom() - 14.0,
        ))
        .constrain_to(constrain_bounds)
        .show(ui.ctx(), |ui| {
            overlay_frame().show(ui, |ui| {
                ui.set_width(left_w - 28.0);
                ui.horizontal(|ui| {
                    status_dot(ui, status_color(telemetry.status));
                    ui.label(
                        egui::RichText::new(state_label(telemetry))
                            .font(semibold_font(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let resp = pill_toggle_switch(ui, preview_enabled, "Live Preview 30 FPS");
                        if resp.changed() {
                            actions.preview_toggled = true;
                            bridge.set_preview_enabled(*preview_enabled);
                        }
                        ui.label(
                            egui::RichText::new("30 FPS")
                                .font(mono_font(10.5))
                                .color(TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(6.0);
                let (div_rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width().max(120.0), 1.0),
                    Sense::hover(),
                );
                ui.painter().line_segment(
                    [
                        Pos2::new(div_rect.left(), div_rect.center().y),
                        Pos2::new(div_rect.right(), div_rect.center().y),
                    ],
                    Stroke::new(1.0, BORDER_ROW),
                );
                ui.add_space(6.0);

                if telemetry.action_log.is_empty() {
                    let hint = if matches!(
                        telemetry.status,
                        RuntimeStatus::ModelsMissing
                            | RuntimeStatus::VisionError
                            | RuntimeStatus::CameraError
                    ) {
                        "See center notice for diagnostic details."
                    } else if telemetry.paused || telemetry.status == RuntimeStatus::Paused {
                        "Tracking paused. Press Resume to start."
                    } else {
                        "No recent events. Raise hand in view."
                    };
                    ui.label(egui::RichText::new(hint).size(11.5).color(TEXT_MUTED));
                } else {
                    for entry in telemetry.action_log.iter().rev().take(4) {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("+{}ms", entry.elapsed_ms))
                                    .font(mono_font(10.5))
                                    .color(TEXT_MUTED),
                            );
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(format!(
                                        "{} · {}",
                                        short_state_tag(entry.state),
                                        entry.summary
                                    ))
                                    .size(11.5)
                                    .color(TEXT_PRIMARY),
                                )
                                .truncate(),
                            );
                        });
                    }
                }
            });
        });

    let perf_pos = Pos2::new(stage_rect.right() - 14.0, stage_rect.bottom() - 14.0);
    egui::Area::new(Id::unique("live_hud_perf"))
        .order(Order::Middle)
        .pivot(Align2::RIGHT_BOTTOM)
        .fixed_pos(perf_pos)
        .constrain_to(constrain_bounds)
        .show(ui.ctx(), |ui| {
            draw_performance_card(ui, telemetry, HUD_RIGHT_W);
        });

    let cta_pos = Pos2::new(
        stage_rect.right() - 14.0,
        stage_rect.bottom() - 14.0 - PERF_CARD_TOTAL_H - 10.0,
    );
    egui::Area::new(Id::unique("live_hud_cta"))
        .order(Order::Middle)
        .pivot(Align2::RIGHT_BOTTOM)
        .fixed_pos(cta_pos)
        .constrain_to(constrain_bounds)
        .show(ui.ctx(), |ui| {
            draw_hero_cta_card(ui, telemetry, bridge, HUD_RIGHT_W);
        });

    actions
}

fn draw_performance_card(ui: &mut egui::Ui, telemetry: &TelemetrySnapshot, width: f32) {
    let inner_w = width - 28.0;
    overlay_frame().show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_width(inner_w);
            ui.set_min_height(PERF_INNER_H);
            ui.set_max_height(PERF_INNER_H);
            ui.spacing_mut().item_spacing.y = 4.0;

            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, 18.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.label(
                        egui::RichText::new("PERFORMANCE")
                            .font(semibold_font(10.5))
                            .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::Frame::new()
                            .fill(BADGE_BG)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&telemetry.active_provider)
                                        .font(mono_font(10.0))
                                        .color(BADGE_TEXT),
                                );
                            });
                    });
                },
            );

            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, 22.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.1} ms", telemetry.latency.total_ms))
                            .font(mono_font(16.5))
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{:.0} FPS", telemetry.latency.fps))
                                .font(mono_font(11.5))
                                .color(TEXT_MUTED),
                        );
                    });
                },
            );

            draw_mini_white_sparkline(ui, &telemetry.latency_history_ms, inner_w);
        });
    });
}

fn draw_hero_cta_card(
    ui: &mut egui::Ui,
    telemetry: &TelemetrySnapshot,
    bridge: &RuntimeBridge,
    width: f32,
) {
    let cta_title = if telemetry.paused {
        "Resume Control →"
    } else {
        "Pause Control →"
    };
    let sub_copy = match (telemetry.status, telemetry.paused) {
        (RuntimeStatus::CameraError, true) => "Camera error · Click to retry",
        (RuntimeStatus::CameraError, false) => "Reconnecting camera...",
        (RuntimeStatus::ModelsMissing, _) => "Models missing · See notice",
        (RuntimeStatus::VisionError, _) => "Vision error · See notice",
        (_, true) => "Webcam off · 0% CPU",
        (_, false) => "Active · Ctrl+Shift+Alt+A",
    };

    let desired = egui::vec2(width, CTA_CARD_H);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let bg = if resp.hovered() {
            Color32::from_rgb(0xE4, 0xE4, 0xE7)
        } else {
            ACCENT_WHITE
        };
        let painter = ui.painter();
        painter.add(overlay_shadow().as_shape(rect, CornerRadius::same(16)));
        painter.rect_filled(rect, CornerRadius::same(16), bg);

        let inner = rect.shrink(14.0);
        painter.text(
            inner.left_top(),
            Align2::LEFT_TOP,
            sub_copy,
            egui::FontId::proportional(11.0),
            Color32::from_rgb(0x52, 0x52, 0x5B),
        );
        painter.text(
            inner.left_bottom(),
            Align2::LEFT_BOTTOM,
            cta_title,
            semibold_font(14.5),
            INK_DARK,
        );
    }

    if resp.clicked() {
        bridge.send(ControlCommand::SetPaused(!telemetry.paused));
    }
}

fn draw_mini_white_sparkline(ui: &mut egui::Ui, samples: &[f32], width: f32) {
    let w = width.max(80.0);
    let h = 24.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), Sense::hover());
    let painter = ui.painter_at(rect);

    if samples.len() < 2 {
        painter.line_segment(
            [
                Pos2::new(rect.left(), rect.bottom() - 2.0),
                Pos2::new(rect.right(), rect.bottom() - 2.0),
            ],
            Stroke::new(1.0, BORDER_ROW),
        );
        return;
    }

    let max_val = samples.iter().copied().fold(15.0_f32, f32::max).max(1.0);
    let n = samples.len() - 1;
    let mut pts = Vec::with_capacity(samples.len());
    for (i, &ms) in samples.iter().enumerate() {
        let x = rect.left() + (i as f32 / n as f32) * rect.width();
        let y = rect.bottom() - 2.0 - (ms / max_val).clamp(0.0, 1.0) * (rect.height() - 4.0);
        pts.push(Pos2::new(x, y));
    }
    painter.add(egui::Shape::line(pts, Stroke::new(1.6, ACCENT_WHITE)));
}

fn state_label(telemetry: &TelemetrySnapshot) -> &'static str {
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

const fn short_state_tag(state: GestureState) -> &'static str {
    match state {
        GestureState::NoHand => "Standby",
        GestureState::Tracking => "Move",
        GestureState::FistClutch => "Clutch",
        GestureState::LeftPinchPending => "Click",
        GestureState::LeftDragging => "Drag",
        GestureState::RightPinchPending => "Right",
        GestureState::MiddlePinchPending => "Middle",
        GestureState::ScrollActive => "Scroll",
        GestureState::ZoomActive => "Zoom",
        GestureState::PinkySwipeArmed => "3F",
        GestureState::IndexSwipeArmed => "4F",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preview::PreviewCanvas;
    use airbornesis_core::{ActionLogEntry, GestureState, LatencySample};

    #[test]
    fn live_stage_toggles_preview_and_pause_and_suppresses_hud_when_wizard_open() {
        let snap = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            tracking_mode_label: "Tracking".to_string(),
            active_provider: "CPU".to_string(),
            latency: LatencySample {
                total_ms: 5.4,
                fps: 60.0,
                ..LatencySample::default()
            },
            latency_history_ms: vec![5.0, 5.4, 5.2],
            action_log: vec![ActionLogEntry {
                elapsed_ms: 120,
                state: GestureState::LeftPinchPending,
                summary: "Left Click".to_string(),
            }],
            ..TelemetrySnapshot::default()
        };
        let (bridge, _rx) = RuntimeBridge::new(snap.clone());
        let cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let mut preview_enabled = true;

        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(820.0, 520.0),
            )),
            ..Default::default()
        };

        // Run 2 frames so egui::Area completes its Frame-1 sizing pass cleanly.
        let mut out_with_hud = egui::FullOutput::default();
        for _ in 0..2 {
            out_with_hud.textures_delta.clear();
            out_with_hud = ctx.run_ui(raw.clone(), |ui| {
                let _ = show(
                    ui,
                    &cfg,
                    &snap,
                    &bridge,
                    &preview,
                    &mut preview_enabled,
                    false,
                );
            });
        }
        out_with_hud.textures_delta.clear();
        let mut cta_y = None;
        let mut perf_y = None;
        let mut ms_bounds = None;
        let mut fps_bounds = None;
        for s in &out_with_hud.shapes {
            if let egui::Shape::Text(t) = &s.shape {
                let txt = t.galley.text();
                if txt.contains("Pause Control") {
                    cta_y = Some(t.pos.y);
                } else if txt == "PERFORMANCE" {
                    perf_y = Some(t.pos.y);
                } else if txt == "5.4 ms" {
                    ms_bounds = Some((t.pos.x, t.pos.x + t.galley.rect.width(), t.pos.y));
                } else if txt == "60 FPS" {
                    fps_bounds = Some((t.pos.x, t.pos.y));
                }
            }
        }
        let cta_y = cta_y.expect("Live stage must show inverted white Hero CTA");
        let perf_y = perf_y.expect("Live stage must show PERFORMANCE card");
        assert!(
            cta_y < perf_y,
            "CTA card ({cta_y:.1}) must sit vertically stacked above PERFORMANCE card ({perf_y:.1})"
        );
        let (ms_left, ms_right, ms_y) = ms_bounds.expect("latency ms text");
        let (fps_left, fps_y) = fps_bounds.expect("FPS text");
        assert!(
            ms_y > perf_y && (ms_y - fps_y).abs() < 12.0,
            "latency ({ms_y:.1}) and FPS ({fps_y:.1}) must sit cleanly on a row below PERFORMANCE ({perf_y:.1})"
        );
        assert!(
            ms_right + 4.0 <= fps_left && ms_left < fps_left,
            "5.4 ms right ({ms_right:.1}) must not overlap 60 FPS left ({fps_left:.1})"
        );

        let mut out_suppressed = ctx.run_ui(raw, |ui| {
            let _ = show(
                ui,
                &cfg,
                &snap,
                &bridge,
                &preview,
                &mut preview_enabled,
                true,
            );
        });
        out_suppressed.textures_delta.clear();
        let suppressed_hero_cta = out_suppressed.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Pause Control"),
            _ => false,
        });
        assert!(
            !suppressed_hero_cta,
            "floating HUD Areas must be suppressed when CalibrationWizard is open"
        );
    }

    #[test]
    fn live_hud_reports_models_missing_instead_of_paused_when_runtime_blocked() {
        let snap = TelemetrySnapshot {
            status: RuntimeStatus::ModelsMissing,
            status_detail: "Missing ONNX files".to_string(),
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let (bridge, _rx) = RuntimeBridge::new(snap.clone());
        let cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let mut preview_enabled = true;
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(820.0, 520.0),
            )),
            ..Default::default()
        };

        let mut out = egui::FullOutput::default();
        for _ in 0..2 {
            out.textures_delta.clear();
            out = ctx.run_ui(raw.clone(), |ui| {
                let _ = show(
                    ui,
                    &cfg,
                    &snap,
                    &bridge,
                    &preview,
                    &mut preview_enabled,
                    false,
                );
            });
        }
        out.textures_delta.clear();
        let has_models_missing_hud = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text() == "Models Missing",
            _ => false,
        });
        assert!(
            has_models_missing_hud,
            "bottom-left HUD must label ModelsMissing as Models Missing even when paused=true"
        );
    }

    #[test]
    fn live_hud_shows_reconnecting_and_retry_copy_for_camera_error() {
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(820.0, 520.0),
            )),
            ..Default::default()
        };
        let cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let mut preview_enabled = true;

        for (paused, expected_cta_sub, expected_stage) in [
            (false, "Reconnecting camera...", "Reconnecting Camera..."),
            (true, "Camera error · Click to retry", "Camera Unavailable"),
        ] {
            let snap = TelemetrySnapshot {
                status: RuntimeStatus::CameraError,
                status_detail: "Camera disconnected".to_string(),
                paused,
                ..TelemetrySnapshot::default()
            };
            let (bridge, _rx) = RuntimeBridge::new(snap.clone());
            let mut out = egui::FullOutput::default();
            for _ in 0..2 {
                out.textures_delta.clear();
                out = ctx.run_ui(raw.clone(), |ui| {
                    let _ = show(
                        ui,
                        &cfg,
                        &snap,
                        &bridge,
                        &preview,
                        &mut preview_enabled,
                        false,
                    );
                });
            }
            out.textures_delta.clear();
            let texts: Vec<String> = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
                    _ => None,
                })
                .collect();
            assert!(
                texts.iter().any(|t| t == expected_cta_sub),
                "expected CTA subcopy '{expected_cta_sub}', got {texts:?}"
            );
            assert!(
                texts.iter().any(|t| t == expected_stage),
                "expected stage heading '{expected_stage}', got {texts:?}"
            );
        }
    }
}

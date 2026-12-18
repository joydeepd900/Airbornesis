use airbornesis_core::{AppConfig, PointerConfig, TelemetrySnapshot};
use eframe::egui;

use crate::preview::PreviewCanvas;
use crate::widgets::{
    bento_card, bento_grid_2col, minimal_slider_f32, minimal_slider_u32, page_header,
    pill_toggle_switch, setting_row,
};

pub fn show(ui: &mut egui::Ui, config: &mut AppConfig) -> bool {
    let preview = PreviewCanvas::default();
    let snap = TelemetrySnapshot {
        paused: true,
        ..TelemetrySnapshot::default()
    };
    let mut pip = None;
    show_with_pip(ui, config, &preview, &snap, false, &mut pip)
}

pub fn show_with_pip(
    ui: &mut egui::Ui,
    config: &mut AppConfig,
    preview: &PreviewCanvas,
    telemetry: &TelemetrySnapshot,
    preview_enabled: bool,
    pip_override: &mut Option<bool>,
) -> bool {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            page_header(
                ui,
                "Pointer & Feel",
                Some("Velocity ballistics, One Euro smoothing, and click anti-drift bounds"),
            );
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            PreviewCanvas::pip_toggle_chip(ui, telemetry.paused, pip_override);
        });
    });
    ui.add_space(10.0);

    preview.draw_pip_toggle_row(ui, config, telemetry, preview_enabled, pip_override);

    let mut state = (config, false);
    bento_grid_2col(
        ui,
        14.0,
        &mut state,
        |ui, (config, changed)| {
            if bento_card(
                ui,
                "Tracking & Acceleration",
                Some("Cursor glide feel and filtering"),
                Some("Reset"),
                |ui| {
                    setting_row(
                        ui,
                        "Sensitivity",
                        Some("Overall pointer speed multiplier"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.sensitivity,
                                0.2..=3.0,
                                0.05,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Acceleration",
                        Some("Linear curve to touchpad velocity ramp"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.acceleration,
                                0.0..=1.0,
                                0.05,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Smoothness",
                        Some("Snappy raw response to silky One Euro"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.smoothness,
                                0.0..=1.0,
                                0.05,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Dwell Stabilization",
                        Some("Calm stationary cursor tremor on tiny targets"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.pointer.dwell_damping,
                                "Dwell Stabilization",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Predictive Lead",
                        Some("Velocity-gated latency compensation"),
                        false,
                        true,
                        |ui| {
                            *changed |= minimal_slider_u32(
                                ui,
                                &mut config.pointer.predictive_lead_ms,
                                0..=25,
                                " ms",
                            );
                        },
                    );
                },
            ) {
                config.pointer = PointerConfig::default();
                *changed = true;
            }
        },
        |ui, (config, changed)| {
            let _ = bento_card(
                ui,
                "Click & Active Zone",
                Some("Pinch timing and normalized hand box"),
                None,
                |ui| {
                    setting_row(
                        ui,
                        "Micro-Deadzone",
                        Some("Ignores sub-pixel tremor while stationary"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.deadzone,
                                0.0..=0.005,
                                0.0001,
                                4,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Click-Lookback",
                        Some("Rewinds cursor drift before pinch release"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_u32(
                                ui,
                                &mut config.pointer.click_lookback_ms,
                                0..=140,
                                " ms",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Drag Hold",
                        Some("Hold duration to lock left-button drag"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_u32(
                                ui,
                                &mut config.pointer.drag_hold_ms,
                                100..=700,
                                " ms",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Double-Click Snap",
                        Some("Rewinds micro-drift on repeat clicks (0 off)"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_u32(
                                ui,
                                &mut config.pointer.double_click_snap_ms,
                                0..=800,
                                " ms",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Zone Left",
                        Some("Horizontal start margin"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.active_zone[0],
                                0.0..=0.45,
                                0.01,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Zone Right",
                        Some("Horizontal end margin"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.active_zone[2],
                                0.55..=1.0,
                                0.01,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Zone Top",
                        Some("Vertical start margin"),
                        true,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.active_zone[1],
                                0.0..=0.45,
                                0.01,
                                2,
                                "",
                            );
                        },
                    );
                    setting_row(
                        ui,
                        "Zone Bottom",
                        Some("Vertical end margin"),
                        false,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.pointer.active_zone[3],
                                0.55..=1.0,
                                0.01,
                                2,
                                "",
                            );
                        },
                    );
                },
            );
        },
    );

    let (config, changed) = state;
    if changed {
        config.validate();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preview::PreviewCanvas;
    use airbornesis_core::TelemetrySnapshot;

    #[test]
    fn pointer_tab_renders_two_bento_cards_and_pip_toggle() {
        let mut cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let snap = TelemetrySnapshot {
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let mut pip_override = None;
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = show_with_pip(ui, &mut cfg, &preview, &snap, true, &mut pip_override);
        });
        out.textures_delta.clear();
        let has_tracking_card = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Tracking & Acceleration"),
            _ => false,
        });
        assert!(
            has_tracking_card,
            "Pointer tab must render Tracking & Acceleration bento card"
        );
    }

    #[test]
    fn pointer_tab_renders_double_click_snap_row() {
        let mut cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let snap = TelemetrySnapshot {
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let mut pip_override = None;
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 640.0),
                )),
                ..Default::default()
            },
            |ui| {
                let _ = show_with_pip(ui, &mut cfg, &preview, &snap, true, &mut pip_override);
            },
        );
        out.textures_delta.clear();
        let has_snap = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Double-Click Snap"),
            _ => false,
        });
        assert!(has_snap, "Pointer tab must render Double-Click Snap row");
    }

    #[test]
    fn pointer_tab_renders_dwell_stabilization_row() {
        let mut cfg = AppConfig::default();
        let preview = PreviewCanvas::default();
        let snap = TelemetrySnapshot {
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let mut pip_override = None;
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 640.0),
                )),
                ..Default::default()
            },
            |ui| {
                let _ = show_with_pip(ui, &mut cfg, &preview, &snap, true, &mut pip_override);
            },
        );
        out.textures_delta.clear();
        let has_dwell = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Dwell Stabilization"),
            _ => false,
        });
        assert!(has_dwell, "Pointer tab must render Dwell Stabilization row");
    }
}

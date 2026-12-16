use std::path::Path;

use airbornesis_core::{AppConfig, TelemetrySnapshot, UinputStatus};
use eframe::egui::{self, Color32, CornerRadius, Pos2, Stroke};

use crate::theme::{
    ACCENT_WHITE, BADGE_BG, BADGE_TEXT, BG_STAGE, BORDER_HAIRLINE, STATUS_ACTIVE, STATUS_PAUSED,
    TEXT_MUTED, TEXT_PRIMARY, mono_font,
};
use crate::widgets::{
    bento_card, bento_grid_2col, ghost_text_button, page_header, pill_toggle_switch, setting_row,
    status_dot,
};

const UDEV_SNIPPET: &str = "\
echo 'KERNEL==\"uinput\", MODE=\"0660\", GROUP=\"input\", OPTIONS+=\"static_node=uinput\"' | sudo tee /etc/udev/rules.d/99-airbornesis-uinput.rules
sudo usermod -aG input \"$USER\"
sudo udevadm control --reload-rules && sudo udevadm trigger";

pub fn show(
    ui: &mut egui::Ui,
    config: &mut AppConfig,
    telemetry: &TelemetrySnapshot,
    config_path: &Path,
) -> bool {
    page_header(
        ui,
        "System",
        Some("Pipeline latency diagnostics, startup defaults, input backend, and config"),
    );
    ui.add_space(12.0);

    let _ = bento_card(
        ui,
        "Diagnostics & Latency",
        Some("Live frame timing breakdown across capture, palm, and landmark stages"),
        None,
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                stat_chip(
                    ui,
                    "Capture",
                    &format!("{:.2} ms", telemetry.latency.capture_ms),
                );
                stat_chip(ui, "Palm", &format!("{:.2} ms", telemetry.latency.palm_ms));
                stat_chip(
                    ui,
                    "Landmark",
                    &format!("{:.2} ms", telemetry.latency.landmark_ms),
                );
                stat_chip(
                    ui,
                    "Total",
                    &format!("{:.2} ms", telemetry.latency.total_ms),
                );
                stat_chip(ui, "FPS", &format!("{:.1}", telemetry.latency.fps));
                stat_chip(ui, "Mode", &telemetry.tracking_mode_label);
            });
            ui.add_space(10.0);
            draw_latency_sparkline(ui, &telemetry.latency_history_ms);
        },
    );

    ui.add_space(14.0);

    let mut state = (config, false);
    bento_grid_2col(
        ui,
        14.0,
        &mut state,
        |ui, (config, changed)| {
            let _ = bento_card(
                ui,
                "Startup & Hotkeys",
                Some("Tray launch behavior and global pause shortcut"),
                None,
                |ui| {
                    setting_row(
                        ui,
                        "Start Minimized",
                        Some("Launch directly into the system tray"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.general.start_minimized,
                                "Start Minimized to Tray",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Start Paused",
                        Some("Keep webcam off until manually resumed"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.general.start_paused,
                                "Start Paused",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Global Hotkey",
                        Some(if cfg!(target_os = "linux") {
                            "Wayland uses DE compositor shortcut or tray"
                        } else {
                            "Toggles spatial control from any window"
                        }),
                        false,
                        true,
                        |ui| {
                            egui::Frame::new()
                                .fill(BADGE_BG)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(10, 4))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(&config.general.toggle_hotkey)
                                            .font(mono_font(12.0))
                                            .color(BADGE_TEXT),
                                    );
                                });
                        },
                    );
                },
            );
        },
        |ui, (config, changed)| {
            let _ = bento_card(
                ui,
                "Environment & Config",
                Some("OS input injection health and configuration file"),
                None,
                |ui| {
                    match telemetry.uinput_status {
                        UinputStatus::Available => {
                            ui.horizontal(|ui| {
                                status_dot(ui, STATUS_ACTIVE);
                                ui.label(
                                    egui::RichText::new("/dev/uinput Writable & Ready")
                                        .size(13.0)
                                        .color(TEXT_PRIMARY),
                                );
                            });
                        }
                        UinputStatus::PermissionDenied | UinputStatus::MissingDevice => {
                            egui::Frame::new()
                                .fill(BG_STAGE)
                                .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                                .corner_radius(CornerRadius::same(12))
                                .inner_margin(12.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        status_dot(ui, STATUS_PAUSED);
                                        ui.label(
                                            egui::RichText::new(
                                                "Linux /dev/uinput permission missing — run once:",
                                            )
                                            .size(12.5)
                                            .color(TEXT_PRIMARY),
                                        );
                                    });
                                    ui.add_space(6.0);
                                    let mut snippet = UDEV_SNIPPET.to_string();
                                    ui.add(
                                        egui::TextEdit::multiline(&mut snippet)
                                            .desired_rows(3)
                                            .desired_width(f32::INFINITY)
                                            .font(egui::TextStyle::Monospace),
                                    );
                                    ui.add_space(6.0);
                                    if ui.button("Copy udev Command").clicked() {
                                        ui.ctx().copy_text(UDEV_SNIPPET.to_string());
                                    }
                                });
                        }
                        UinputStatus::NotApplicable => {
                            ui.horizontal(|ui| {
                                status_dot(ui, STATUS_ACTIVE);
                                ui.label(
                                    egui::RichText::new("Win32 SendInput Backend Ready")
                                        .size(13.0)
                                        .color(TEXT_PRIMARY),
                                );
                            });
                        }
                    }

                    ui.add_space(10.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("Config: {}", config_path.display()))
                                .font(mono_font(11.5))
                                .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Copy Config Path").clicked() {
                            ui.ctx().copy_text(config_path.display().to_string());
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ghost_text_button(ui, "Reset All Settings", true).clicked() {
                                **config = AppConfig::default();
                                *changed = true;
                            }
                        });
                    });
                },
            );
        },
    );

    state.1
}

fn stat_chip(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.label(egui::RichText::new(label).size(11.0).color(TEXT_MUTED));
        ui.label(
            egui::RichText::new(value)
                .font(mono_font(13.0))
                .color(TEXT_PRIMARY),
        );
    });
}

fn draw_latency_sparkline(ui: &mut egui::Ui, samples: &[f32]) {
    let width = ui.available_width().max(200.0);
    let height = 64.0;
    let (rect, _resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(12), BG_STAGE);
    painter.rect_stroke(
        rect,
        CornerRadius::same(12),
        Stroke::new(1.0, BORDER_HAIRLINE),
        egui::StrokeKind::Inside,
    );

    if samples.len() < 2 {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Latency sparkline waiting for frames...",
            egui::FontId::proportional(11.5),
            TEXT_MUTED,
        );
        return;
    }

    let max_val = samples.iter().copied().fold(15.0_f32, f32::max).max(1.0);
    let n = samples.len() - 1;
    let bottom_y = rect.bottom() - 6.0;
    let mut pts = Vec::with_capacity(samples.len());
    for (i, &ms) in samples.iter().enumerate() {
        let x = rect.left() + 8.0 + (i as f32 / n as f32) * (rect.width() - 16.0);
        let y = bottom_y - (ms / max_val).clamp(0.0, 1.0) * (rect.height() - 14.0);
        pts.push(Pos2::new(x, y));
    }

    let fill_col = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    let mut mesh = egui::Mesh::default();
    for pair in pts.windows(2) {
        let p0 = pair[0];
        let p1 = pair[1];
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(p0, fill_col);
        mesh.colored_vertex(p1, fill_col);
        mesh.colored_vertex(Pos2::new(p1.x, bottom_y), fill_col);
        mesh.colored_vertex(Pos2::new(p0.x, bottom_y), fill_col);
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    if !mesh.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }

    painter.add(egui::Shape::line(pts, Stroke::new(2.0, ACCENT_WHITE)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_tab_renders_diagnostics_startup_and_environment_bento_cards() {
        let mut cfg = AppConfig::default();
        let snap = TelemetrySnapshot {
            uinput_status: UinputStatus::PermissionDenied,
            latency_history_ms: vec![4.0, 5.5, 4.8],
            ..TelemetrySnapshot::default()
        };
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = show(ui, &mut cfg, &snap, Path::new("test_config.toml"));
        });
        out.textures_delta.clear();
        let has_diag_card = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Diagnostics & Latency"),
            _ => false,
        });
        let has_udev = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Copy udev Command"),
            _ => false,
        });
        assert!(
            has_diag_card,
            "System tab must render Diagnostics & Latency card"
        );
        assert!(has_udev, "System tab must keep Linux udev helper card");

        // Fluctuating non-convex samples must triangulate via Shape::Mesh, not closed PathShape.
        let has_mesh_fill = out
            .shapes
            .iter()
            .any(|s| matches!(s.shape, egui::Shape::Mesh(_)));
        let has_closed_path = out
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Path(p) if p.closed));
        assert!(
            has_mesh_fill && !has_closed_path,
            "sparkline area fill must use trapezoid mesh instead of closed convex polygon"
        );
    }
}

use airbornesis_core::{
    AppConfig, CameraConfig, ComputeConfig, ComputeProvider, ControlCommand, LandmarkBackend,
    RuntimeBridge, TelemetrySnapshot,
};
use eframe::egui;

use crate::preview::PreviewCanvas;
use crate::theme::{STATUS_PAUSED, TEXT_MUTED};
use crate::widgets::{
    bento_card, bento_grid_2col, minimal_slider_u32, page_header, pill_toggle_switch,
    segmented_control, setting_row, setting_row_wide,
};

pub fn show(
    ui: &mut egui::Ui,
    config: &mut AppConfig,
    telemetry: &TelemetrySnapshot,
    bridge: &RuntimeBridge,
) -> bool {
    let preview = PreviewCanvas::default();
    let mut pip = None;
    show_with_pip(ui, config, telemetry, bridge, &preview, false, &mut pip)
}

pub fn show_with_pip(
    ui: &mut egui::Ui,
    config: &mut AppConfig,
    telemetry: &TelemetrySnapshot,
    bridge: &RuntimeBridge,
    preview: &PreviewCanvas,
    preview_enabled: bool,
    pip_override: &mut Option<bool>,
) -> bool {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            page_header(
                ui,
                "Camera & Compute",
                Some("Webcam capture preferences and local ONNX execution provider"),
            );
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            PreviewCanvas::pip_toggle_chip(ui, telemetry.paused, pip_override);
        });
    });
    ui.add_space(10.0);

    preview.draw_pip_toggle_row(ui, config, telemetry, preview_enabled, pip_override);

    if telemetry.active_provider.contains("fallback") {
        ui.label(
            egui::RichText::new(format!(
                "Execution provider fell back cleanly: {}",
                telemetry.active_provider
            ))
            .size(12.0)
            .color(STATUS_PAUSED),
        );
        ui.add_space(8.0);
    }

    let mut state = (config, false);
    bento_grid_2col(
        ui,
        14.0,
        &mut state,
        |ui, (config, changed)| {
            if bento_card(
                ui,
                "Camera Input",
                Some("Device selection, capture rate, and idle throttling"),
                Some("Reset"),
                |ui| {
                    let selected_label = telemetry
                        .cameras
                        .iter()
                        .find(|c| c.index == config.camera.device_index)
                        .map(|c| format!("#{} {}", c.index, c.name))
                        .unwrap_or_else(|| format!("Camera #{}", config.camera.device_index));

                    setting_row_wide(ui, "Device", Some("Active webcam source"), true, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            egui::ComboBox::from_id_salt("cam_device_combo")
                                .width(142.0)
                                .truncate()
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    if telemetry.cameras.is_empty() {
                                        *changed |= ui
                                            .selectable_value(
                                                &mut config.camera.device_index,
                                                0,
                                                "Camera #0 (Default)",
                                            )
                                            .changed();
                                    } else {
                                        for cam in &telemetry.cameras {
                                            *changed |= ui
                                                .selectable_value(
                                                    &mut config.camera.device_index,
                                                    cam.index,
                                                    format!("#{} {}", cam.index, cam.name),
                                                )
                                                .changed();
                                        }
                                    }
                                });
                            if ui.button("Refresh").clicked() {
                                bridge.send(ControlCommand::RefreshCameras);
                            }
                        });
                    });

                    setting_row_wide(
                        ui,
                        "Preferred FPS",
                        Some("Requested webcam frame rate"),
                        true,
                        |ui| {
                            *changed |= segmented_control(
                                ui,
                                &mut config.camera.preferred_fps,
                                &[(30, "30 FPS"), (60, "60 FPS")],
                            );
                        },
                    );

                    setting_row(
                        ui,
                        "Selfie Mirror",
                        Some("Flip horizontal camera orientation"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.camera.mirror_horizontal,
                                "Selfie Mirror",
                            )
                            .changed();
                        },
                    );

                    setting_row(
                        ui,
                        "Crowd Filter",
                        Some("Ignore smaller background hands behind your desk"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.camera.crowd_filter,
                                "Crowd Filter",
                            )
                            .changed();
                        },
                    );

                    setting_row(
                        ui,
                        "Idle Power Saver",
                        Some("Palm search FPS when no hand is in view"),
                        false,
                        true,
                        |ui| {
                            *changed |= minimal_slider_u32(
                                ui,
                                &mut config.camera.idle_search_fps,
                                3..=15,
                                " FPS",
                            );
                        },
                    );
                },
            ) {
                config.camera = CameraConfig::default();
                config.compute = ComputeConfig::default();
                *changed = true;
            }
        },
        |ui, (config, changed)| {
            let _ = bento_card(
                ui,
                "Inference Engine",
                Some("ONNX Runtime execution provider and threads"),
                None,
                |ui| {
                    let providers = if telemetry.available_providers.is_empty() {
                        vec![ComputeProvider::Cpu]
                    } else {
                        telemetry.available_providers.clone()
                    };
                    let options: Vec<(ComputeProvider, &str)> = providers
                        .into_iter()
                        .map(|p| {
                            let label = match p {
                                ComputeProvider::Cpu => "CPU",
                                ComputeProvider::DirectMl => "DirectML",
                                ComputeProvider::Cuda => "CUDA",
                                ComputeProvider::OpenVino => "OpenVINO",
                            };
                            (p, label)
                        })
                        .collect();

                    setting_row_wide(
                        ui,
                        "Landmark Model",
                        Some("Optional experimental model (MediaPipe is default)"),
                        true,
                        |ui| {
                            *changed |= segmented_control(
                                ui,
                                &mut config.compute.landmark_backend,
                                &[
                                    (LandmarkBackend::MediaPipe, "MediaPipe"),
                                    (LandmarkBackend::HandNet, "HandNet (Beta)"),
                                ],
                            );
                        },
                    );

                    if config.compute.landmark_backend == LandmarkBackend::HandNet {
                        setting_row(
                            ui,
                            "Action Assist",
                            Some("Optional neural left-pinch assist"),
                            true,
                            false,
                            |ui| {
                                *changed |= pill_toggle_switch(
                                    ui,
                                    &mut config.gestures.use_action_head_fusion,
                                    "Action Assist",
                                )
                                .changed();
                            },
                        );
                    }

                    setting_row_wide(
                        ui,
                        "Execution Provider",
                        Some("Hardware backend for local ONNX inference"),
                        true,
                        |ui| {
                            *changed |=
                                segmented_control(ui, &mut config.compute.provider, &options);
                        },
                    );

                    let mut threads_u32 = config.compute.intra_threads as u32;
                    setting_row(
                        ui,
                        "ONNX Intra Threads",
                        Some("Keep low to leave CPU headroom for apps"),
                        true,
                        true,
                        |ui| {
                            if minimal_slider_u32(ui, &mut threads_u32, 1..=8, "") {
                                config.compute.intra_threads = threads_u32 as usize;
                                *changed = true;
                            }
                        },
                    );

                    ui.add_space(6.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "Active provider: {} (falls back cleanly to CPU on session error)",
                                telemetry.active_provider
                            ))
                            .size(11.5)
                            .color(TEXT_MUTED),
                        )
                        .wrap(),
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

    #[test]
    fn camera_tab_renders_inference_engine_bento_without_int8() {
        let mut cfg = AppConfig::default();
        let snap = TelemetrySnapshot {
            active_provider: "CPU".to_string(),
            available_providers: vec![
                ComputeProvider::Cpu,
                ComputeProvider::DirectMl,
                ComputeProvider::Cuda,
                ComputeProvider::OpenVino,
            ],
            cameras: vec![airbornesis_core::CameraDescriptor {
                index: 0,
                name: "USB 2.0 HD UVC Ultra Wide WebCam Integrated Array Device".to_string(),
                description: String::new(),
            }],
            ..TelemetrySnapshot::default()
        };
        let (bridge, _rx) = RuntimeBridge::new(snap.clone());
        let preview = PreviewCanvas::default();
        let mut pip_override = None;
        let ctx = egui::Context::default();
        let mut actual_w = 0.0_f32;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 540.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_max_width(708.0);
                let _ = show_with_pip(
                    ui,
                    &mut cfg,
                    &snap,
                    &bridge,
                    &preview,
                    true,
                    &mut pip_override,
                );
                actual_w = ui.min_rect().width();
            },
        );
        out.textures_delta.clear();
        let has_engine_card = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Inference Engine"),
            _ => false,
        });
        let has_int8 = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().to_ascii_lowercase().contains("int8"),
            _ => false,
        });
        assert!(
            has_engine_card,
            "Camera tab must render Inference Engine bento card"
        );
        assert!(!has_int8, "Camera tab must never mention INT8");
        assert!(
            actual_w <= 708.0,
            "long camera name + 4 EPs must not overflow 708px container (got {actual_w:.1})"
        );
    }

    fn collect_shapes(
        shape: &egui::Shape,
        out_texts: &mut Vec<(String, egui::Pos2, f32)>,
        out_rects: &mut Vec<egui::Rect>,
    ) {
        match shape {
            egui::Shape::Text(t) => {
                out_texts.push((t.galley.text().to_string(), t.pos, t.galley.size().y));
            }
            egui::Shape::Rect(r) => out_rects.push(r.rect),
            egui::Shape::Vec(items) => {
                for item in items {
                    collect_shapes(item, out_texts, out_rects);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn camera_tab_renders_and_toggles_crowd_filter() {
        let mut cfg = AppConfig::default();
        assert!(!cfg.camera.crowd_filter);

        let snap = TelemetrySnapshot::default();
        let (bridge, _rx) = RuntimeBridge::new(snap.clone());
        let preview = PreviewCanvas::default();
        let mut pip_override = None;
        let ctx = egui::Context::default();

        let render = |cfg: &mut AppConfig, pip: &mut Option<bool>, raw: egui::RawInput| {
            let mut changed = false;
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(800.0, 640.0),
                    )),
                    ..raw
                },
                |ui| {
                    ui.set_max_width(708.0);
                    changed = show_with_pip(ui, cfg, &snap, &bridge, &preview, true, pip);
                },
            );
            out.textures_delta.clear();
            (out, changed)
        };

        let (out1, _) = render(&mut cfg, &mut pip_override, egui::RawInput::default());
        let mut texts = Vec::new();
        let mut rects = Vec::new();
        for clipped in &out1.shapes {
            collect_shapes(&clipped.shape, &mut texts, &mut rects);
        }

        let label_cy = texts
            .iter()
            .find(|(text, _, _)| text == "Crowd Filter")
            .map(|(_, pos, h)| pos.y + 0.5 * h)
            .expect("Camera tab must render Crowd Filter setting row");

        let switch_center = rects
            .iter()
            .filter(|r| (r.width() - 38.0).abs() < 0.5 && (r.height() - 20.0).abs() < 0.5)
            .min_by(|a, b| {
                (a.center().y - label_cy)
                    .abs()
                    .total_cmp(&(b.center().y - label_cy).abs())
            })
            .filter(|r| (r.center().y - label_cy).abs() < 18.0)
            .map(|r| r.center())
            .expect("Crowd Filter row must include a pill toggle switch");

        let click_raw = egui::RawInput {
            events: vec![
                egui::Event::PointerMoved(switch_center),
                egui::Event::PointerButton {
                    pos: switch_center,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: switch_center,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };

        let (_, changed) = render(&mut cfg, &mut pip_override, click_raw);
        assert!(changed, "clicking Crowd Filter switch must report changed");
        assert!(
            cfg.camera.crowd_filter,
            "clicking Crowd Filter switch must enable config.camera.crowd_filter"
        );
    }
}

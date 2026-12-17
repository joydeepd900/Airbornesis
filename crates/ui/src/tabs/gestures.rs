use airbornesis_core::{
    AppConfig, GesturesConfig, LinuxWorkspaceShortcut, SwipeHorizontalAction, SwipeVerticalAction,
    TelemetrySnapshot,
};
use eframe::egui;

use crate::theme::{STATUS_PAUSED, TEXT_MUTED};
use crate::widgets::{
    bento_card, bento_grid_2col, minimal_slider_f32, page_header, pill_toggle_switch,
    segmented_control, setting_row, setting_row_wide,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinchPreset {
    Tight,
    Balanced,
    Relaxed,
}

impl PinchPreset {
    fn from_enter_ratio(enter: f32) -> Self {
        if enter <= 0.255 {
            Self::Tight
        } else if enter >= 0.305 {
            Self::Relaxed
        } else {
            Self::Balanced
        }
    }

    fn ratios(self) -> (f32, f32) {
        match self {
            Self::Tight => (0.24, 0.34),
            Self::Balanced => (0.28, 0.38),
            Self::Relaxed => (0.32, 0.42),
        }
    }
}

pub fn show(ui: &mut egui::Ui, config: &mut AppConfig, telemetry: &TelemetrySnapshot) -> bool {
    let sync_active = config.gestures.sync_touchpad_swipes && telemetry.touchpad_sync.supported;
    let (three_tag, four_tag) = finger_role_tags(config.gestures.swap_swipe_fingers);

    page_header(
        ui,
        "Gestures",
        Some("Pinches, 2D smooth scrolling, zoom, and multi-finger virtual boxes"),
    );
    ui.add_space(12.0);

    let mut state = (config, false);
    bento_grid_2col(
        ui,
        14.0,
        &mut state,
        |ui, (config, changed)| {
            if bento_card(
                ui,
                "Clicks & Scrolling",
                Some("Pinch thresholds and 2D scroll tuning"),
                Some("Reset"),
                |ui| {
                    setting_row(
                        ui,
                        "Right Click",
                        Some("Quick Thumb + Middle pinch"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_right_click,
                                "Right Click",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Middle Click",
                        Some("Quick Thumb + Ring pinch"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_middle_click,
                                "Middle Click",
                            )
                            .changed();
                        },
                    );

                    let mut current_preset =
                        PinchPreset::from_enter_ratio(config.gestures.pinch_enter_ratio);
                    setting_row_wide(
                        ui,
                        "Pinch Sensitivity",
                        Some("Trigger distance threshold"),
                        true,
                        |ui| {
                            if segmented_control(
                                ui,
                                &mut current_preset,
                                &[
                                    (PinchPreset::Tight, "Tight"),
                                    (PinchPreset::Balanced, "Balanced"),
                                    (PinchPreset::Relaxed, "Relaxed"),
                                ],
                            ) {
                                let (enter, exit) = current_preset.ratios();
                                config.gestures.pinch_enter_ratio = enter;
                                config.gestures.pinch_exit_ratio = exit;
                                *changed = true;
                            }
                        },
                    );

                    setting_row(
                        ui,
                        "2D Scroll",
                        Some("Index + Middle glide with palm brake"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_scroll,
                                "Enable 2D Scroll",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Natural Direction",
                        Some("Hand up scrolls content up"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.scroll_natural,
                                "Natural Direction",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Axis Lock",
                        Some("Keep straight vertical or horizontal motion"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.scroll_axis_lock,
                                "Axis Lock",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Kinetic Inertia",
                        Some("Smooth coasting after scroll release"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.scroll_inertia,
                                "Kinetic Inertia",
                            )
                            .changed();
                        },
                    );
                    setting_row(
                        ui,
                        "Scroll Speed",
                        Some("2D scroll multiplier"),
                        false,
                        true,
                        |ui| {
                            *changed |= minimal_slider_f32(
                                ui,
                                &mut config.gestures.scroll_speed,
                                0.3..=3.0,
                                0.05,
                                2,
                                "x",
                            );
                        },
                    );
                },
            ) {
                config.gestures = GesturesConfig::default();
                *changed = true;
            }
        },
        |ui, (config, changed)| {
            let _ = bento_card(
                ui,
                "Zoom & Multi-Finger Swipes",
                Some("V-spread zoom and fingertip virtual boxes"),
                None,
                |ui| {
                    setting_row(
                        ui,
                        "Pinch Zoom",
                        Some("Thumb + Index + Middle V-spread (Ctrl+Wheel)"),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_zoom,
                                "Pinch Zoom",
                            )
                            .changed();
                        },
                    );
                    let three_helper = format!("Active on {three_tag} fingertip box");
                    setting_row(
                        ui,
                        "3-Finger Swipes",
                        Some(&three_helper),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_three_finger_swipe,
                                "3-Finger Swipes",
                            )
                            .changed();
                        },
                    );
                    let four_helper = format!("Active on {four_tag} fingertip box");
                    setting_row(
                        ui,
                        "4-Finger Swipes",
                        Some(&four_helper),
                        true,
                        false,
                        |ui| {
                            *changed |= pill_toggle_switch(
                                ui,
                                &mut config.gestures.enable_four_finger_swipe,
                                "4-Finger Swipes",
                            )
                            .changed();
                        },
                    );

                    let swap_helper = if config.gestures.swap_swipe_fingers {
                        "3F: Index · 4F: Pinky"
                    } else {
                        "3F: Pinky · 4F: Index"
                    };
                    setting_row(ui, "Swap 3F ↔ 4F", Some(swap_helper), true, false, |ui| {
                        let resp = pill_toggle_switch(
                                ui,
                                &mut config.gestures.swap_swipe_fingers,
                                "Swap 3F and 4F fingers",
                            )
                            .on_hover_text(
                                "Swap Pinky and Index swipe assignments without changing saved actions or Windows Touchpad Sync.",
                            );
                        if resp.changed() {
                            *changed = true;
                        }
                    });

                    let sync_helper = if telemetry.touchpad_sync.supported {
                        "Mirror Windows Precision Touchpad settings"
                    } else {
                        "Windows 11 Precision Touchpad only"
                    };
                    setting_row(
                        ui,
                        "Windows Touchpad Sync",
                        Some(sync_helper),
                        true,
                        false,
                        |ui| {
                            ui.add_enabled_ui(telemetry.touchpad_sync.supported, |ui| {
                                *changed |= pill_toggle_switch(
                                    ui,
                                    &mut config.gestures.sync_touchpad_swipes,
                                    "Windows Touchpad Sync",
                                )
                                .changed();
                            });
                        },
                    );

                    if !telemetry.touchpad_sync.detail.is_empty()
                        && (config.gestures.sync_touchpad_swipes
                            || !telemetry.touchpad_sync.supported)
                    {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&telemetry.touchpad_sync.detail)
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            )
                            .wrap(),
                        );
                        if let Some(note) = &telemetry.touchpad_sync.unsupported_note {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(note).size(11.0).color(STATUS_PAUSED),
                                )
                                .wrap(),
                            );
                        }
                        ui.add_space(4.0);
                    }

                    let (eff3_h, eff3_v) = config
                        .gestures
                        .effective_three_finger_actions(&telemetry.touchpad_sync);
                    *changed |= swipe_action_rows(
                        ui,
                        "3f_bank",
                        &format!("3F ({three_tag}) Horiz"),
                        &format!("3F ({three_tag}) Vert"),
                        sync_active,
                        false,
                        eff3_h,
                        eff3_v,
                        &mut config.gestures.swipe_horizontal_action,
                        &mut config.gestures.swipe_vertical_action,
                    );

                    let (eff4_h, eff4_v) = config
                        .gestures
                        .effective_four_finger_actions(&telemetry.touchpad_sync);
                    let show_linux_workspace = cfg!(target_os = "linux");
                    *changed |= swipe_action_rows(
                        ui,
                        "4f_bank",
                        &format!("4F ({four_tag}) Horiz"),
                        &format!("4F ({four_tag}) Vert"),
                        sync_active,
                        show_linux_workspace,
                        eff4_h,
                        eff4_v,
                        &mut config.gestures.four_finger_swipe_horizontal_action,
                        &mut config.gestures.four_finger_swipe_vertical_action,
                    );
                    if show_linux_workspace {
                        *changed |= linux_workspace_shortcut_row(
                            ui,
                            &mut config.gestures.linux_workspace_shortcut,
                        );
                    }
                },
            );
        },
    );

    let (config, changed) = state;
    ui.add_space(8.0);
    ui.add(
        egui::Label::new(
            egui::RichText::new(format!(
                "Tip: Raise only {three_tag} (3F) or only {four_tag} (4F) with other fingers curled, pause 75 ms to lock the box, then push an edge or glide Up/Down for Volume."
            ))
            .size(11.5)
            .color(TEXT_MUTED),
        )
        .wrap(),
    );

    if changed {
        config.validate();
    }
    changed
}

const fn finger_role_tags(swapped: bool) -> (&'static str, &'static str) {
    if swapped {
        ("Index", "Pinky")
    } else {
        ("Pinky", "Index")
    }
}

fn horizontal_action_label(action: SwipeHorizontalAction) -> &'static str {
    match action {
        SwipeHorizontalAction::VirtualDesktop => "Virtual Desktops",
        SwipeHorizontalAction::AltTab => "Alt-Tab Window Switch",
        SwipeHorizontalAction::MediaTracks => "Media Tracks",
        SwipeHorizontalAction::Disabled => "Disabled",
    }
}

fn vertical_action_label(action: SwipeVerticalAction) -> &'static str {
    match action {
        SwipeVerticalAction::Overview => "Overview / Show Desktop",
        SwipeVerticalAction::WindowMaxMin => "Window Max / Restore-Min",
        SwipeVerticalAction::Volume => "Audio Volume (Glide)",
        SwipeVerticalAction::Disabled => "Disabled",
    }
}

fn linux_workspace_shortcut_label(preset: LinuxWorkspaceShortcut) -> &'static str {
    match preset {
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

fn linux_workspace_shortcut_row(ui: &mut egui::Ui, preset: &mut LinuxWorkspaceShortcut) -> bool {
    let mut changed = false;
    setting_row_wide(
        ui,
        "Linux Workspace Keys",
        Some("GNOME/XFCE/KDE: Ctrl+Alt+Arrows · COSMIC: Super+Ctrl+Up/Dn"),
        false,
        |ui| {
            egui::ComboBox::from_id_salt("linux_workspace_shortcut_combo")
                .width(176.0)
                .truncate()
                .selected_text(linux_workspace_shortcut_label(*preset))
                .show_ui(ui, |ui| {
                    for option in [
                        LinuxWorkspaceShortcut::Auto,
                        LinuxWorkspaceShortcut::SuperPageUpDown,
                        LinuxWorkspaceShortcut::CtrlAltArrows,
                        LinuxWorkspaceShortcut::SuperCtrlArrows,
                        LinuxWorkspaceShortcut::SuperAltArrows,
                        LinuxWorkspaceShortcut::CtrlAltUpDown,
                        LinuxWorkspaceShortcut::SuperCtrlUpDown,
                        LinuxWorkspaceShortcut::SuperTab,
                    ] {
                        changed |= ui
                            .selectable_value(
                                preset,
                                option,
                                linux_workspace_shortcut_label(option),
                            )
                            .changed();
                    }
                });
        },
    );
    changed
}

#[allow(clippy::too_many_arguments)]
fn swipe_action_rows(
    ui: &mut egui::Ui,
    id_prefix: &str,
    horiz_label: &str,
    vert_label: &str,
    sync_active: bool,
    keep_bottom_divider: bool,
    effective_horiz: SwipeHorizontalAction,
    effective_vert: SwipeVerticalAction,
    manual_horiz: &mut SwipeHorizontalAction,
    manual_vert: &mut SwipeVerticalAction,
) -> bool {
    let mut changed = false;

    setting_row_wide(ui, horiz_label, None, true, |ui| {
        ui.add_enabled_ui(!sync_active, |ui| {
            egui::ComboBox::from_id_salt(format!("{id_prefix}_horiz_combo"))
                .width(176.0)
                .truncate()
                .selected_text(horizontal_action_label(effective_horiz))
                .show_ui(ui, |ui| {
                    for option in [
                        SwipeHorizontalAction::VirtualDesktop,
                        SwipeHorizontalAction::AltTab,
                        SwipeHorizontalAction::MediaTracks,
                        SwipeHorizontalAction::Disabled,
                    ] {
                        changed |= ui
                            .selectable_value(manual_horiz, option, horizontal_action_label(option))
                            .changed();
                    }
                });
        });
    });

    setting_row_wide(
        ui,
        vert_label,
        None,
        id_prefix == "3f_bank" || keep_bottom_divider,
        |ui| {
            ui.add_enabled_ui(!sync_active, |ui| {
                egui::ComboBox::from_id_salt(format!("{id_prefix}_vert_combo"))
                    .width(176.0)
                    .truncate()
                    .selected_text(vertical_action_label(effective_vert))
                    .show_ui(ui, |ui| {
                        for option in [
                            SwipeVerticalAction::Overview,
                            SwipeVerticalAction::WindowMaxMin,
                            SwipeVerticalAction::Volume,
                            SwipeVerticalAction::Disabled,
                        ] {
                            changed |= ui
                                .selectable_value(
                                    manual_vert,
                                    option,
                                    vertical_action_label(option),
                                )
                                .changed();
                        }
                    });
            });
        },
    );

    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gestures_tab_renders_bento_cards_with_unicode_swap_arrow() {
        let mut cfg = AppConfig::default();
        let snap = TelemetrySnapshot::default();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = show(ui, &mut cfg, &snap);
        });
        out.textures_delta.clear();
        let has_unicode_swap = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Swap 3F ↔ 4F"),
            _ => false,
        });
        let has_ascii_swap = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("<->"),
            _ => false,
        });
        assert!(has_unicode_swap, "Gestures tab must use Unicode ↔ arrow");
        assert!(!has_ascii_swap, "ASCII <-> arrow must be removed");
    }

    #[test]
    fn linux_workspace_shortcut_selector_renders_without_panic() {
        let mut preset = LinuxWorkspaceShortcut::Auto;
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = linux_workspace_shortcut_row(ui, &mut preset);
        });
        out.textures_delta.clear();
        let has_label = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Linux Workspace Keys"),
            _ => false,
        });
        assert!(has_label);
    }
}

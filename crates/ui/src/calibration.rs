use std::time::Instant;

use airbornesis_core::{
    AppConfig, ControlCommand, GestureState, RuntimeBridge, TelemetrySnapshot, Vec2,
};
use eframe::egui::{self, CornerRadius, Order, Stroke};

use crate::theme::{
    ACCENT_WHITE, BADGE_BG, BADGE_TEXT, BORDER_HAIRLINE, INK_DARK, STATUS_ACTIVE, STATUS_PAUSED,
    STATUS_STANDBY, TEXT_MUTED, TEXT_PRIMARY, mono_font, semibold_font,
};
use crate::widgets::status_dot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalibrationStep {
    #[default]
    HandCheck,
    ComfortBox,
    PracticeSandbox,
}

#[derive(Debug, Clone)]
pub struct CalibrationWizard {
    pub open: bool,
    pub step: CalibrationStep,
    steady_since: Option<Instant>,
    pub steady_progress: f32,
    pub captured_min: Option<Vec2>,
    pub captured_max: Option<Vec2>,
    pub practiced_click: bool,
    pub practiced_fist: bool,
    pub practiced_scroll: bool,
    prev_state: GestureState,
    scroll_value: f32,
}

impl Default for CalibrationWizard {
    fn default() -> Self {
        Self {
            open: false,
            step: CalibrationStep::HandCheck,
            steady_since: None,
            steady_progress: 0.0,
            captured_min: None,
            captured_max: None,
            practiced_click: false,
            practiced_fist: false,
            practiced_scroll: false,
            prev_state: GestureState::NoHand,
            scroll_value: 0.0,
        }
    }
}

impl CalibrationWizard {
    pub fn open_and_enable_sandbox(&mut self, bridge: &RuntimeBridge) {
        *self = Self {
            open: true,
            ..Self::default()
        };
        bridge.send(ControlCommand::SetSandboxMode(true));
        bridge.send(ControlCommand::SetPaused(false));
    }

    pub fn close_and_disable_sandbox(&mut self, bridge: &RuntimeBridge) {
        self.open = false;
        bridge.send(ControlCommand::SetSandboxMode(false));
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        telemetry: &TelemetrySnapshot,
        config: &mut AppConfig,
        bridge: &RuntimeBridge,
    ) -> bool {
        if !self.open {
            return false;
        }

        let mut config_changed = false;
        let mut keep_open = true;

        egui::Window::new("First-Run Calibration Wizard")
            .order(Order::Foreground)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .fixed_size(egui::vec2(520.0, 368.0))
            .open(&mut keep_open)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    step_badge(ui, "1. Hand Check", self.step == CalibrationStep::HandCheck);
                    ui.colored_label(TEXT_MUTED, "›");
                    step_badge(
                        ui,
                        "2. Comfort Box",
                        self.step == CalibrationStep::ComfortBox,
                    );
                    ui.colored_label(TEXT_MUTED, "›");
                    step_badge(
                        ui,
                        "3. Gesture Sandbox",
                        self.step == CalibrationStep::PracticeSandbox,
                    );
                });
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                match self.step {
                    CalibrationStep::HandCheck => {
                        self.ui_hand_check(ui, telemetry);
                    }
                    CalibrationStep::ComfortBox => {
                        config_changed |= self.ui_comfort_box(ui, telemetry, config);
                    }
                    CalibrationStep::PracticeSandbox => {
                        self.ui_practice_sandbox(ui, telemetry);
                    }
                }

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Skip / Cancel").clicked() {
                        self.close_and_disable_sandbox(bridge);
                    }

                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| match self.step {
                            CalibrationStep::HandCheck => {
                                if primary_cta_button(ui, "Next →").clicked() {
                                    self.step = CalibrationStep::ComfortBox;
                                }
                            }
                            CalibrationStep::ComfortBox => {
                                if primary_cta_button(ui, "Next →").clicked() {
                                    self.step = CalibrationStep::PracticeSandbox;
                                }
                                if ui.button("← Back").clicked() {
                                    self.step = CalibrationStep::HandCheck;
                                }
                            }
                            CalibrationStep::PracticeSandbox => {
                                if primary_cta_button(ui, "Finish & Enable Live Control").clicked()
                                {
                                    self.close_and_disable_sandbox(bridge);
                                    config_changed = true;
                                }
                                if ui.button("← Back").clicked() {
                                    self.step = CalibrationStep::ComfortBox;
                                }
                            }
                        },
                    );
                });
            });

        if !keep_open && self.open {
            self.close_and_disable_sandbox(bridge);
        }

        config_changed
    }

    fn ui_hand_check(&mut self, ui: &mut egui::Ui, telemetry: &TelemetrySnapshot) {
        ui.label(
            egui::RichText::new("Step 1 — Camera & Hand Check")
                .font(semibold_font(16.0))
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Raise your dominant hand comfortably at chest/desk height in view of the camera.",
            )
            .color(TEXT_MUTED),
        );
        ui.add_space(12.0);

        if let Some(lm) = &telemetry.latest_landmarks
            && lm.confidence >= 0.50
        {
            let since = self.steady_since.get_or_insert_with(Instant::now);
            self.steady_progress = (since.elapsed().as_secs_f32() / 1.0).clamp(0.0, 1.0);
        } else {
            self.steady_since = None;
            self.steady_progress = 0.0;
        }

        ui.add(
            egui::ProgressBar::new(self.steady_progress)
                .fill(ACCENT_WHITE)
                .show_percentage()
                .text(if self.steady_progress >= 1.0 {
                    "21 landmarks locked steadily!"
                } else {
                    "Hold hand steady for 1 second..."
                }),
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if self.steady_progress >= 1.0 {
                status_dot(ui, STATUS_ACTIVE);
                ui.colored_label(TEXT_PRIMARY, "Hand detected cleanly. Ready for Step 2.");
            } else {
                status_dot(ui, STATUS_STANDBY);
                ui.colored_label(TEXT_MUTED, &telemetry.status_detail);
            }
        });
    }

    fn ui_comfort_box(
        &mut self,
        ui: &mut egui::Ui,
        telemetry: &TelemetrySnapshot,
        config: &mut AppConfig,
    ) -> bool {
        let mut changed = false;
        ui.label(
            egui::RichText::new("Step 2 — Comfort Box Calibration")
                .font(semibold_font(16.0))
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Sweep gently around your comfortable wrist range (top-left to bottom-right) \
                 without moving your shoulder, then apply or keep the default 70% box.",
            )
            .color(TEXT_MUTED),
        );
        ui.add_space(10.0);

        if let Some(lm) = &telemetry.latest_landmarks {
            let anchor = lm.palm_anchor();
            self.captured_min = Some(match self.captured_min {
                Some(m) => Vec2::new(m.x.min(anchor.x), m.y.min(anchor.y)),
                None => anchor,
            });
            self.captured_max = Some(match self.captured_max {
                Some(m) => Vec2::new(m.x.max(anchor.x), m.y.max(anchor.y)),
                None => anchor,
            });
        }

        if let (Some(min_p), Some(max_p)) = (self.captured_min, self.captured_max) {
            ui.label(
                egui::RichText::new(format!(
                    "Observed wrist sweep: [{:.2}, {:.2}] → [{:.2}, {:.2}]",
                    min_p.x, min_p.y, max_p.x, max_p.y
                ))
                .font(mono_font(12.5))
                .color(TEXT_PRIMARY),
            );
        } else {
            ui.colored_label(TEXT_MUTED, "No palm sweep samples captured yet.");
        }

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.button("Apply Captured Comfort Box").clicked()
                && let (Some(min_p), Some(max_p)) = (self.captured_min, self.captured_max)
            {
                config.pointer.active_zone = fit_comfort_box(min_p, max_p);
                config.validate();
                changed = true;
            }
            if ui.button("Use Default 70% Box").clicked() {
                config.pointer.active_zone = [0.15, 0.15, 0.85, 0.85];
                changed = true;
            }
            if ui.button("Clear Sweep").clicked() {
                self.captured_min = None;
                self.captured_max = None;
            }
        });

        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(format!(
                "Current Active Zone: [{:.2}, {:.2}, {:.2}, {:.2}]",
                config.pointer.active_zone[0],
                config.pointer.active_zone[1],
                config.pointer.active_zone[2],
                config.pointer.active_zone[3]
            ))
            .font(mono_font(12.0))
            .color(TEXT_MUTED),
        );
        changed
    }

    fn ui_practice_sandbox(&mut self, ui: &mut egui::Ui, telemetry: &TelemetrySnapshot) {
        ui.label(
            egui::RichText::new("Step 3 — Pinch & Fist Practice (Sandboxed)")
                .font(semibold_font(16.0))
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "OS clicks are paused here. Practice each gesture safely inside this sandbox:",
            )
            .color(TEXT_MUTED),
        );
        ui.add_space(10.0);

        let cur = telemetry.gesture_state;
        if matches!(
            cur,
            GestureState::LeftPinchPending | GestureState::LeftDragging
        ) || (self.prev_state == GestureState::LeftPinchPending && cur == GestureState::Tracking)
        {
            self.practiced_click = true;
        }
        if cur == GestureState::FistClutch {
            self.practiced_fist = true;
        }
        if cur == GestureState::ScrollActive {
            self.practiced_scroll = true;
            self.scroll_value = (self.scroll_value + 0.04).min(1.0);
        }
        self.prev_state = cur;

        sandbox_check_row(
            ui,
            "1. Pinch Thumb + Index (Left Click)",
            self.practiced_click,
        );
        sandbox_check_row(ui, "2. Clench Fist (Clutch Freeze)", self.practiced_fist);
        sandbox_check_row(
            ui,
            "3. Raise Index + Middle (2D Scroll)",
            self.practiced_scroll,
        );

        ui.add_space(10.0);
        ui.add(
            egui::ProgressBar::new(self.scroll_value)
                .fill(ACCENT_WHITE)
                .text("Sandbox Scroll Indicator"),
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            status_dot(ui, STATUS_PAUSED);
            ui.label(
                egui::RichText::new(format!("Live Pose: {:?}", telemetry.gesture_state))
                    .font(mono_font(12.0))
                    .color(TEXT_MUTED),
            );
        });
    }
}

#[must_use]
pub fn fit_comfort_box(min_p: Vec2, max_p: Vec2) -> [f32; 4] {
    let w = (max_p.x - min_p.x).max(0.15);
    let h = (max_p.y - min_p.y).max(0.15);
    let cx = 0.5 * (min_p.x + max_p.x);
    let cy = 0.5 * (min_p.y + max_p.y);
    [
        (cx - 0.5 * w).clamp(0.05, 0.45),
        (cy - 0.5 * h).clamp(0.05, 0.45),
        (cx + 0.5 * w).clamp(0.55, 0.95),
        (cy + 0.5 * h).clamp(0.55, 0.95),
    ]
}

fn primary_cta_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            egui::RichText::new(label)
                .font(semibold_font(12.5))
                .color(INK_DARK),
        )
        .fill(ACCENT_WHITE)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(8)),
    )
}

fn step_badge(ui: &mut egui::Ui, label: &str, active: bool) {
    let (fill, text_col, stroke) = if active {
        (ACCENT_WHITE, INK_DARK, Stroke::NONE)
    } else {
        (BADGE_BG, BADGE_TEXT, Stroke::new(1.0, BORDER_HAIRLINE))
    };
    egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(label)
                    .font(semibold_font(11.5))
                    .color(text_col),
            );
        });
}

fn sandbox_check_row(ui: &mut egui::Ui, label: &str, passed: bool) {
    ui.horizontal(|ui| {
        status_dot(
            ui,
            if passed {
                STATUS_ACTIVE
            } else {
                STATUS_STANDBY
            },
        );
        ui.label(egui::RichText::new(label).color(if passed { TEXT_PRIMARY } else { TEXT_MUTED }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfort_box_fits_padded_bounds_clamped_to_unit() {
        let fitted = fit_comfort_box(Vec2::new(0.22, 0.25), Vec2::new(0.78, 0.75));
        assert!((fitted[0] - 0.22).abs() < 1e-5);
        assert!((fitted[1] - 0.25).abs() < 1e-5);
        assert!((fitted[2] - 0.78).abs() < 1e-5);
        assert!((fitted[3] - 0.75).abs() < 1e-5);

        let tiny = fit_comfort_box(Vec2::new(0.5, 0.5), Vec2::new(0.51, 0.51));
        assert!(tiny[2] - tiny[0] >= 0.10);
        assert!(tiny[3] - tiny[1] >= 0.10);
    }
}

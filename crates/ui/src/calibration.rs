use std::path::Path;
use std::time::{Duration, Instant};

use airbornesis_core::{
    AppConfig, ControlCommand, GestureState, HandLandmarks, LandmarkBackend,
    MIN_CALIBRATION_SAMPLES_PER_CLASS, RuntimeBridge, TelemetrySnapshot, Vec2,
    fit_personal_click_profile_for_backend,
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
    PersonalClick,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum PersonalClickPhase {
    #[default]
    Ready,
    RecordOpen,
    RecordLeft,
    RecordRight,
    Complete {
        elapsed_ms: u32,
        acc_pct: u32,
    },
    Failed(String),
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
    personal_phase: PersonalClickPhase,
    personal_phase_started: Option<Instant>,
    open_samples: Vec<HandLandmarks>,
    left_samples: Vec<HandLandmarks>,
    right_samples: Vec<HandLandmarks>,
    last_captured_lm: Option<HandLandmarks>,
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
            personal_phase: PersonalClickPhase::Ready,
            personal_phase_started: None,
            open_samples: Vec::new(),
            left_samples: Vec::new(),
            right_samples: Vec::new(),
            last_captured_lm: None,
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

    pub fn open_personal_click_and_enable_sandbox(&mut self, bridge: &RuntimeBridge) {
        *self = Self {
            open: true,
            step: CalibrationStep::PersonalClick,
            ..Self::default()
        };
        bridge.send(ControlCommand::SetSandboxMode(true));
        bridge.send(ControlCommand::SetPaused(false));
    }

    pub fn start_personal_click_capture(&mut self, bridge: &RuntimeBridge) {
        bridge.send(ControlCommand::SetSandboxMode(true));
        bridge.send(ControlCommand::SetPaused(false));
        self.personal_phase = PersonalClickPhase::RecordOpen;
        self.personal_phase_started = Some(Instant::now());
        self.open_samples.clear();
        self.left_samples.clear();
        self.right_samples.clear();
        self.last_captured_lm = None;
    }

    pub fn step_personal_click_capture(
        &mut self,
        lm: &HandLandmarks,
        phase_elapsed_s: f32,
        config_path: &Path,
        bridge: &RuntimeBridge,
    ) {
        self.step_personal_click_capture_for_backend(
            lm,
            phase_elapsed_s,
            config_path,
            bridge,
            LandmarkBackend::MediaPipe,
        );
    }

    pub fn step_personal_click_capture_for_backend(
        &mut self,
        lm: &HandLandmarks,
        phase_elapsed_s: f32,
        config_path: &Path,
        bridge: &RuntimeBridge,
        model_backend: LandmarkBackend,
    ) {
        let is_new_sample = self.last_captured_lm.as_ref() != Some(lm) && lm.confidence >= 0.50;
        if is_new_sample {
            self.last_captured_lm = Some(*lm);
        }

        match self.personal_phase {
            PersonalClickPhase::RecordOpen => {
                if is_new_sample {
                    self.open_samples.push(*lm);
                }
                if phase_elapsed_s >= 1.5
                    && self.open_samples.len() >= MIN_CALIBRATION_SAMPLES_PER_CLASS
                {
                    self.personal_phase = PersonalClickPhase::RecordLeft;
                    self.personal_phase_started = Some(Instant::now());
                } else if phase_elapsed_s >= 4.0 {
                    self.personal_phase = PersonalClickPhase::Failed(
                        "Not enough open-hand frames captured. Keep hand clearly in view."
                            .to_string(),
                    );
                }
            }
            PersonalClickPhase::RecordLeft => {
                if is_new_sample {
                    self.left_samples.push(*lm);
                }
                if phase_elapsed_s >= 2.0
                    && self.left_samples.len() >= MIN_CALIBRATION_SAMPLES_PER_CLASS
                {
                    self.personal_phase = PersonalClickPhase::RecordRight;
                    self.personal_phase_started = Some(Instant::now());
                } else if phase_elapsed_s >= 4.5 {
                    self.personal_phase = PersonalClickPhase::Failed(
                        "Not enough left-click pinch frames captured. Retry keeping hand visible."
                            .to_string(),
                    );
                }
            }
            PersonalClickPhase::RecordRight => {
                if is_new_sample {
                    self.right_samples.push(*lm);
                }
                if phase_elapsed_s >= 2.0
                    && self.right_samples.len() >= MIN_CALIBRATION_SAMPLES_PER_CLASS
                {
                    match fit_personal_click_profile_for_backend(
                        &self.open_samples,
                        &self.left_samples,
                        &self.right_samples,
                        model_backend,
                    ) {
                        Ok((profile, summary)) => {
                            let prof_path = AppConfig::personal_click_profile_path(config_path);
                            if let Err(err) = profile.save_atomic(&prof_path) {
                                self.personal_phase = PersonalClickPhase::Failed(format!(
                                    "Failed to save profile: {err}"
                                ));
                            } else {
                                let elapsed_ms = summary.elapsed_ms.round() as u32;
                                let acc_pct = (summary.train_accuracy * 100.0).round() as u32;
                                bridge.send(ControlCommand::ApplyPersonalProfile(Some(Box::new(
                                    profile,
                                ))));
                                self.personal_phase = PersonalClickPhase::Complete {
                                    elapsed_ms,
                                    acc_pct,
                                };
                            }
                        }
                        Err(err) => {
                            self.personal_phase = PersonalClickPhase::Failed(err.to_string());
                        }
                    }
                } else if phase_elapsed_s >= 4.5 {
                    self.personal_phase = PersonalClickPhase::Failed(
                        "Not enough right-click pinch frames captured. Retry keeping hand visible."
                            .to_string(),
                    );
                }
            }
            PersonalClickPhase::Ready
            | PersonalClickPhase::Complete { .. }
            | PersonalClickPhase::Failed(_) => {}
        }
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
        config_path: &Path,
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
            .fixed_size(egui::vec2(560.0, 392.0))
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
                        "3. Sandbox",
                        self.step == CalibrationStep::PracticeSandbox,
                    );
                    ui.colored_label(TEXT_MUTED, "›");
                    step_badge(
                        ui,
                        "4. Left-Click Fit",
                        self.step == CalibrationStep::PersonalClick,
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
                    CalibrationStep::PersonalClick => {
                        self.ui_personal_click_fit(
                            ctx,
                            ui,
                            telemetry,
                            config.compute.landmark_backend,
                            config_path,
                            bridge,
                        );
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
                                if ui.button("Optional Click Fit →").clicked() {
                                    self.step = CalibrationStep::PersonalClick;
                                }
                                if ui.button("← Back").clicked() {
                                    self.step = CalibrationStep::ComfortBox;
                                }
                            }
                            CalibrationStep::PersonalClick => {
                                if primary_cta_button(ui, "Finish & Enable Live Control").clicked()
                                {
                                    self.close_and_disable_sandbox(bridge);
                                    config_changed = true;
                                }
                                if ui.button("← Back").clicked() {
                                    self.step = CalibrationStep::PracticeSandbox;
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

    fn ui_personal_click_fit(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        telemetry: &TelemetrySnapshot,
        model_backend: LandmarkBackend,
        config_path: &Path,
        bridge: &RuntimeBridge,
    ) {
        ui.label(
            egui::RichText::new("Step 4 — Personal 3-Pose Left-Click Calibration (Sandboxed)")
                .font(semibold_font(16.0))
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Teaches Airbornesis your natural slightly tilted Left-Click while separating Open Hover and Right-Click (~5.5 s total; hold each pose steady, local CPU only).",
            )
            .color(TEXT_MUTED),
        );
        ui.add_space(10.0);

        if matches!(
            self.personal_phase,
            PersonalClickPhase::RecordOpen
                | PersonalClickPhase::RecordLeft
                | PersonalClickPhase::RecordRight
        ) {
            ctx.request_repaint_after(Duration::from_millis(33));
            let elapsed = self
                .personal_phase_started
                .map_or(0.0, |t| t.elapsed().as_secs_f32());
            if let Some(lm) = &telemetry.latest_landmarks {
                self.step_personal_click_capture_for_backend(
                    lm,
                    elapsed,
                    config_path,
                    bridge,
                    model_backend,
                );
            } else if elapsed >= 4.5 {
                self.personal_phase = PersonalClickPhase::Failed(
                    "No hand detected during calibration. Keep hand in view and retry.".to_string(),
                );
            }
        }

        match &self.personal_phase {
            PersonalClickPhase::Ready => {
                if telemetry.personal_click_calibrated {
                    let pct = telemetry
                        .personal_click_accuracy
                        .map_or(100, |a| (a * 100.0).round() as u32);
                    ui.colored_label(
                        TEXT_PRIMARY,
                        format!("Active profile loaded ({pct}% fit). Re-record anytime below:"),
                    );
                } else {
                    ui.colored_label(
                        TEXT_MUTED,
                        "Phases: Hold 1.5s Open Hover  ->  Hold 2.0s Left-Click (tilted/straight)  ->  Hold 2.0s Right-Click",
                    );
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if primary_cta_button(ui, "Start ~5.5s Calibration").clicked() {
                        self.start_personal_click_capture(bridge);
                    }
                    if telemetry.personal_click_calibrated && ui.button("Clear Profile").clicked() {
                        let prof_path = AppConfig::personal_click_profile_path(config_path);
                        let _ = std::fs::remove_file(prof_path);
                        bridge.send(ControlCommand::ApplyPersonalProfile(None));
                    }
                });
            }
            PersonalClickPhase::RecordOpen
            | PersonalClickPhase::RecordLeft
            | PersonalClickPhase::RecordRight => {
                let elapsed = self
                    .personal_phase_started
                    .map_or(0.0, |t| t.elapsed().as_secs_f32());
                let (title, target_s, count) = match self.personal_phase {
                    PersonalClickPhase::RecordOpen => (
                        "1/3 · Hold hand comfortably OPEN & hover lightly",
                        1.5_f32,
                        self.open_samples.len(),
                    ),
                    PersonalClickPhase::RecordLeft => (
                        "2/3 · Hold natural TILTED Left-Click pinch steady (Thumb + Index)",
                        2.0_f32,
                        self.left_samples.len(),
                    ),
                    _ => (
                        "3/3 · Hold natural Right-Click pinch steady (Thumb + Middle)",
                        2.0_f32,
                        self.right_samples.len(),
                    ),
                };
                ui.label(
                    egui::RichText::new(title)
                        .font(semibold_font(14.0))
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(8.0);
                ui.add(
                    egui::ProgressBar::new((elapsed / target_s).clamp(0.0, 1.0))
                        .fill(ACCENT_WHITE)
                        .show_percentage()
                        .text(format!("Captured {count} samples")),
                );
            }
            PersonalClickPhase::Complete {
                elapsed_ms,
                acc_pct,
            } => {
                ui.horizontal(|ui| {
                    status_dot(ui, STATUS_ACTIVE);
                    ui.colored_label(
                        TEXT_PRIMARY,
                        format!(
                            "Calibrated in {elapsed_ms} ms ({acc_pct}% fit · Protected vs Right-Click)"
                        ),
                    );
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Re-Record").clicked() {
                        self.start_personal_click_capture(bridge);
                    }
                    if ui.button("Clear Profile").clicked() {
                        let prof_path = AppConfig::personal_click_profile_path(config_path);
                        let _ = std::fs::remove_file(prof_path);
                        bridge.send(ControlCommand::ApplyPersonalProfile(None));
                        self.personal_phase = PersonalClickPhase::Ready;
                    }
                });
            }
            PersonalClickPhase::Failed(msg) => {
                ui.colored_label(TEXT_PRIMARY, msg);
                ui.add_space(8.0);
                if ui.button("Retry Calibration").clicked() {
                    self.start_personal_click_capture(bridge);
                }
            }
        }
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

    #[test]
    fn personal_click_wizard_records_3_phases_fits_and_saves_profile() {
        use airbornesis_core::{
            HandLandmarks, PersonalClickProfile, Vec3,
            landmarks::{
                INDEX_DIP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, PINKY_TIP, RING_TIP,
                THUMB_TIP, WRIST,
            },
        };
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "airbornesis_cal_wizard_test_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let cfg_path = dir.join("config.toml");

        let (bridge, cmd_rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let mut wizard = CalibrationWizard::default();
        wizard.open_personal_click_and_enable_sandbox(&bridge);
        assert!(wizard.open);
        assert_eq!(wizard.step, CalibrationStep::PersonalClick);

        let base_hand = |idx_dx: f32, thumb_mid: bool| -> HandLandmarks {
            let mut pts = [Vec3::ZERO; 21];
            pts[WRIST] = Vec3::new(0.50, 0.72, 0.0);
            pts[MIDDLE_MCP] = Vec3::new(0.50, 0.54, 0.0);
            pts[INDEX_PIP] = Vec3::new(0.45, 0.44, 0.0);
            pts[INDEX_DIP] = Vec3::new(0.45, 0.39, 0.0);
            pts[INDEX_TIP] = Vec3::new(0.45 + idx_dx, 0.34, 0.0);
            pts[MIDDLE_TIP] = Vec3::new(0.50, 0.31, 0.0);
            pts[RING_TIP] = Vec3::new(0.55, 0.34, 0.0);
            pts[PINKY_TIP] = Vec3::new(0.60, 0.39, 0.0);
            pts[THUMB_TIP] = if thumb_mid {
                Vec3::new(0.50, 0.345, 0.0)
            } else {
                Vec3::new(0.39 + idx_dx * 0.5, 0.35, 0.0)
            };
            HandLandmarks {
                points: pts,
                world_points: None,
                confidence: 0.98,
                is_right_hand: true,
            }
        };

        wizard.start_personal_click_capture(&bridge);
        for i in 0..16 {
            let elapsed = if i == 15 { 1.6 } else { 0.05 * i as f32 };
            wizard.step_personal_click_capture(
                &base_hand(0.001 * i as f32, false),
                elapsed,
                &cfg_path,
                &bridge,
            );
        }
        for i in 0..16 {
            let elapsed = if i == 15 { 2.1 } else { 0.05 * i as f32 };
            let mut left = base_hand(0.03 + 0.001 * i as f32, false);
            left.points[THUMB_TIP] = Vec3::new(0.43, 0.345, 0.0);
            wizard.step_personal_click_capture(&left, elapsed, &cfg_path, &bridge);
        }
        for i in 0..16 {
            let elapsed = if i == 15 { 2.1 } else { 0.05 * i as f32 };
            wizard.step_personal_click_capture(
                &base_hand(0.001 * i as f32, true),
                elapsed,
                &cfg_path,
                &bridge,
            );
        }

        let profile_path = AppConfig::personal_click_profile_path(&cfg_path);
        let saved = PersonalClickProfile::load_optional(&profile_path)
            .expect("read saved profile")
            .expect("profile file written");
        assert!(saved.train_accuracy >= 0.85);
        let saw_apply = cmd_rx
            .try_iter()
            .any(|c| matches!(c, ControlCommand::ApplyPersonalProfile(Some(_))));
        assert!(saw_apply, "must publish ApplyPersonalProfile(Some(_))");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn personal_click_wizard_rejects_unseparated_poses_without_saving_file() {
        use airbornesis_core::{HandLandmarks, Vec3};
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "airbornesis_cal_reject_test_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let cfg_path = dir.join("config.toml");

        let (bridge, cmd_rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let mut wizard = CalibrationWizard::default();
        wizard.open_personal_click_and_enable_sandbox(&bridge);
        wizard.start_personal_click_capture(&bridge);

        let same_hand = |idx: usize| -> HandLandmarks {
            let mut pts = [Vec3::ZERO; 21];
            pts[0] = Vec3::new(0.50, 0.72, 0.0);
            pts[9] = Vec3::new(0.50, 0.54, 0.0);
            pts[8] = Vec3::new(0.45 + idx as f32 * 0.0002, 0.34, 0.0);
            pts[12] = Vec3::new(0.50, 0.31, 0.0);
            pts[4] = Vec3::new(0.39, 0.35, 0.0);
            HandLandmarks {
                points: pts,
                world_points: None,
                confidence: 0.98,
                is_right_hand: true,
            }
        };

        for step in 0..3 {
            let done_t = if step == 0 { 1.6 } else { 2.1 };
            for i in 0..16 {
                let elapsed = if i == 15 { done_t } else { 0.05 * i as f32 };
                wizard.step_personal_click_capture(
                    &same_hand(i + step * 20),
                    elapsed,
                    &cfg_path,
                    &bridge,
                );
            }
        }

        assert!(
            matches!(wizard.personal_phase, PersonalClickPhase::Failed(_)),
            "identical poses must transition to PersonalClickPhase::Failed, got {:?}",
            wizard.personal_phase
        );
        assert!(
            !AppConfig::personal_click_profile_path(&cfg_path).exists(),
            "failed calibration must not write personal_click.toml"
        );
        assert!(
            !cmd_rx
                .try_iter()
                .any(|c| matches!(c, ControlCommand::ApplyPersonalProfile(Some(_)))),
            "failed calibration must not send ApplyPersonalProfile"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

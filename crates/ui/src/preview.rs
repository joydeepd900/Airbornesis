use airbornesis_core::{
    AppConfig, GestureState, HandLandmarks, PreviewFrame, RuntimeStatus, SWIPE_BOX_RADIUS,
    TelemetrySnapshot, Vec2,
    landmarks::{INDEX_TIP, PINKY_TIP},
};
use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, Pos2, Rect, Stroke, TextureOptions,
};

use crate::theme::{
    ACCENT_WHITE, BADGE_TEXT, BG_STAGE, BORDER_HAIRLINE, INK_DARK, TEXT_MUTED, TEXT_PRIMARY,
    bg_overlay, preview_pill_label_and_color, semibold_font, status_color,
};

const HAND_CONNECTIONS: &[(usize, usize)] = &[
    // Palm & wrist
    (0, 1),
    (0, 5),
    (0, 9),
    (0, 13),
    (0, 17),
    (5, 9),
    (9, 13),
    (13, 17),
    // Thumb
    (1, 2),
    (2, 3),
    (3, 4),
    // Index
    (5, 6),
    (6, 7),
    (7, 8),
    // Middle
    (9, 10),
    (10, 11),
    (11, 12),
    // Ring
    (13, 14),
    (14, 15),
    (15, 16),
    // Pinky
    (17, 18),
    (18, 19),
    (19, 20),
];

#[derive(Default)]
pub struct PreviewCanvas {
    texture: Option<egui::TextureHandle>,
    mirrored_buf: Vec<u8>,
    last_frame_size: (u32, u32),
    last_landmarks: Option<HandLandmarks>,
    last_state: GestureState,
}

impl PreviewCanvas {
    pub fn ingest(&mut self, ctx: &egui::Context, frame: Option<PreviewFrame>) {
        let Some(frame) = frame else {
            return;
        };
        let expected = (frame.width as usize) * (frame.height as usize) * 3;
        if frame.width == 0 || frame.height == 0 || frame.rgb24.len() != expected {
            return;
        }

        let pixels: &[u8] = if frame.mirror_horizontal {
            mirror_rgb24_horizontal(
                &frame.rgb24,
                frame.width as usize,
                frame.height as usize,
                &mut self.mirrored_buf,
            );
            &self.mirrored_buf
        } else {
            &frame.rgb24
        };

        let img = ColorImage::from_rgb([frame.width as usize, frame.height as usize], pixels);
        match self.texture.as_mut() {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => {
                self.texture =
                    Some(ctx.load_texture("camera_preview", img, TextureOptions::LINEAR));
            }
        }
        self.last_frame_size = (frame.width, frame.height);
        self.last_landmarks = frame.landmarks;
        self.last_state = frame.state;
    }

    pub fn clear(&mut self) {
        self.texture = None;
        self.last_landmarks = None;
        self.last_state = GestureState::NoHand;
    }

    pub fn draw_pip(
        &self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        telemetry: &TelemetrySnapshot,
        desired_height: f32,
        preview_active: bool,
    ) {
        let avail_w = ui.available_width().max(220.0);
        let box_h = desired_height.min(avail_w / self.aspect_ratio());
        let (rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, box_h), egui::Sense::hover());
        self.render_in_rect(ui, config, telemetry, rect, preview_active, 16);
    }

    pub fn draw_stage(
        &self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        telemetry: &TelemetrySnapshot,
        stage_rect: Rect,
        preview_active: bool,
    ) {
        self.render_in_rect(ui, config, telemetry, stage_rect, preview_active, 20);
    }

    pub fn draw_pip_toggle_row(
        &self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        telemetry: &TelemetrySnapshot,
        preview_active: bool,
        pip_override: &mut Option<bool>,
    ) {
        let pip_open = pip_override.unwrap_or(!telemetry.paused);
        if pip_open {
            let pip_w = ui.available_width().clamp(220.0, 320.0);
            ui.allocate_ui_with_layout(
                egui::vec2(pip_w, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(pip_w);
                    self.draw_pip(ui, config, telemetry, 168.0, preview_active);
                },
            );
            ui.add_space(12.0);
        }
    }

    pub fn pip_toggle_chip(ui: &mut egui::Ui, paused: bool, pip_override: &mut Option<bool>) {
        let open = pip_override.unwrap_or(!paused);
        let label = if open { "Hide PiP" } else { "Show PiP" };
        let fill = if open {
            crate::theme::ACCENT_WHITE
        } else {
            crate::theme::CONTROL_FILL
        };
        let fg = if open { INK_DARK } else { TEXT_PRIMARY };
        let stroke = if open {
            Stroke::NONE
        } else {
            Stroke::new(1.0, BORDER_HAIRLINE)
        };
        let btn = egui::Button::new(
            egui::RichText::new(label)
                .font(semibold_font(11.5))
                .color(fg),
        )
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(10));
        if ui.add(btn).clicked() {
            *pip_override = Some(!open);
        }
    }

    fn aspect_ratio(&self) -> f32 {
        if self.last_frame_size.0 > 0 && self.last_frame_size.1 > 0 {
            self.last_frame_size.0 as f32 / self.last_frame_size.1 as f32
        } else {
            4.0 / 3.0
        }
    }

    fn render_in_rect(
        &self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        telemetry: &TelemetrySnapshot,
        rect: Rect,
        preview_active: bool,
        corner_radius: u8,
    ) {
        if rect.width() <= 4.0 || rect.height() <= 4.0 {
            return;
        }
        let video_rect = fit_aspect_rect(rect.shrink(1.0), self.aspect_ratio());
        let radius = CornerRadius::same(corner_radius);
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, radius, BG_STAGE);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0, BORDER_HAIRLINE),
            egui::StrokeKind::Inside,
        );

        let runtime_blocked = telemetry.paused
            || matches!(
                telemetry.status,
                RuntimeStatus::Paused
                    | RuntimeStatus::CameraError
                    | RuntimeStatus::ModelsMissing
                    | RuntimeStatus::VisionError
                    | RuntimeStatus::Stopped
            );

        if preview_active
            && !runtime_blocked
            && let Some(tex) = &self.texture
        {
            let img_radius = if (video_rect.width() - rect.width()).abs() < 4.0
                && (video_rect.height() - rect.height()).abs() < 4.0
            {
                CornerRadius::same(corner_radius.saturating_sub(1))
            } else {
                CornerRadius::same(14)
            };
            egui::Image::new(tex)
                .corner_radius(img_radius)
                .paint_at(ui, video_rect);
        } else {
            draw_empty_state(&painter, rect, telemetry, preview_active);
        }

        // Only draw active overlays when actively running and previewing (never over paused/error text).
        let show_overlays = !runtime_blocked
            && preview_active
            && (self.texture.is_some()
                || telemetry.latest_landmarks.is_some()
                || self.last_landmarks.is_some());
        if show_overlays {
            let zone_rect = norm_rect_to_screen(video_rect, config.pointer.active_zone);
            draw_dashed_rect(
                &painter,
                zone_rect,
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 145)),
            );

            if let Some((tip_idx, box_color)) = armed_swipe_visual(telemetry.gesture_state)
                && let Some(origin) = telemetry.swipe_origin
            {
                let to_video = |nx: f32, ny: f32| -> Pos2 {
                    Pos2::new(
                        video_rect.left() + nx.clamp(0.0, 1.0) * video_rect.width(),
                        video_rect.top() + ny.clamp(0.0, 1.0) * video_rect.height(),
                    )
                };
                if telemetry.swipe_volume_active {
                    let top_p = to_video(origin.x, origin.y - 0.16);
                    let mid_p = to_video(origin.x, origin.y);
                    let bot_p = to_video(origin.x, origin.y + 0.16);
                    let dark_casing = Color32::from_rgba_unmultiplied(10, 10, 12, 180);
                    painter.line_segment([top_p, bot_p], Stroke::new(4.0, dark_casing));
                    painter.line_segment([top_p, bot_p], Stroke::new(2.2, ACCENT_WHITE));
                    for pt in [top_p, mid_p, bot_p] {
                        painter.line_segment(
                            [pt - egui::vec2(8.0, 0.0), pt + egui::vec2(8.0, 0.0)],
                            Stroke::new(1.5, ACCENT_WHITE),
                        );
                    }
                    let live_y = telemetry
                        .latest_landmarks
                        .as_ref()
                        .or(self.last_landmarks.as_ref())
                        .map_or(origin.y, |lm| lm.points[tip_idx].y);
                    let thumb_p = to_video(
                        origin.x,
                        live_y.clamp(
                            (origin.y - 0.16).clamp(0.0, 1.0),
                            (origin.y + 0.16).clamp(0.0, 1.0),
                        ),
                    );
                    painter.circle_filled(thumb_p, 7.5, dark_casing);
                    painter.circle_filled(thumb_p, 5.5, ACCENT_WHITE);
                } else {
                    let aspect =
                        (video_rect.width() / video_rect.height().max(1.0)).clamp(0.5, 3.0);
                    let box_rect = norm_rect_to_screen(
                        video_rect,
                        swipe_box_bounds_for_aspect(origin, aspect),
                    );
                    draw_dashed_rect(
                        &painter,
                        box_rect,
                        Stroke::new(3.0, Color32::from_rgba_unmultiplied(10, 10, 12, 150)),
                    );
                    draw_dashed_rect(&painter, box_rect, Stroke::new(1.6, box_color));
                    let origin_p = to_video(origin.x, origin.y);
                    painter.circle_filled(origin_p, 5.0, INK_DARK);
                    painter.circle_filled(origin_p, 3.5, box_color);
                }
            }

            if let Some(lm) = telemetry
                .latest_landmarks
                .as_ref()
                .or(self.last_landmarks.as_ref())
            {
                let to_screen = |nx: f32, ny: f32| -> Pos2 {
                    Pos2::new(
                        video_rect.left() + nx.clamp(0.0, 1.0) * video_rect.width(),
                        video_rect.top() + ny.clamp(0.0, 1.0) * video_rect.height(),
                    )
                };

                let dark_casing = Color32::from_rgba_unmultiplied(10, 10, 12, 165);
                let bone_white = Color32::from_rgba_unmultiplied(255, 255, 255, 220);
                for &(a, b) in HAND_CONNECTIONS {
                    let pa = to_screen(lm.points[a].x, lm.points[a].y);
                    let pb = to_screen(lm.points[b].x, lm.points[b].y);
                    painter.line_segment([pa, pb], Stroke::new(3.2, dark_casing));
                    painter.line_segment([pa, pb], Stroke::new(1.8, bone_white));
                }

                for (idx, pt) in lm.points.iter().enumerate() {
                    let p = to_screen(pt.x, pt.y);
                    let is_tip = matches!(idx, 4 | 8 | 12 | 16 | 20);
                    let radius = if is_tip { 3.8 } else { 2.5 };
                    painter.circle_filled(p, radius + 1.1, dark_casing);
                    painter.circle_filled(
                        p,
                        radius,
                        if is_tip { ACCENT_WHITE } else { BADGE_TEXT },
                    );
                }

                let anchor = lm.palm_anchor();
                let anchor_pos = to_screen(anchor.x, anchor.y);
                painter.circle_filled(
                    anchor_pos,
                    8.5,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 45),
                );
                painter.circle_filled(anchor_pos, 4.5, ACCENT_WHITE);

                let idx_pos = to_screen(lm.points[8].x, lm.points[8].y);
                let ring_stroke = index_pinch_ring_stroke(lm, config, telemetry.gesture_state);
                painter.circle_stroke(idx_pos, 10.5, Stroke::new(3.0, dark_casing));
                painter.circle_stroke(idx_pos, 10.5, ring_stroke);
            }
        }

        // Top-right state pill inside stage.
        let (pill_text, pill_text_col) = preview_pill_label_and_color(telemetry);
        let dot_col = status_color(telemetry.status);
        let pill_rect = Rect::from_min_size(
            Pos2::new(rect.right() - 134.0, rect.top() + 12.0),
            egui::vec2(122.0, 26.0),
        );
        painter.rect_filled(pill_rect, CornerRadius::same(13), bg_overlay());
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(13),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
            egui::StrokeKind::Inside,
        );
        painter.circle_filled(
            Pos2::new(pill_rect.left() + 14.0, pill_rect.center().y),
            3.0,
            dot_col,
        );
        painter.text(
            Pos2::new(pill_rect.left() + 24.0, pill_rect.center().y),
            Align2::LEFT_CENTER,
            pill_text,
            semibold_font(10.5),
            pill_text_col,
        );
    }
}

fn draw_empty_state(
    painter: &egui::Painter,
    rect: Rect,
    telemetry: &TelemetrySnapshot,
    preview_active: bool,
) {
    let center = rect.center();
    match telemetry.status {
        RuntimeStatus::ModelsMissing | RuntimeStatus::VisionError | RuntimeStatus::CameraError => {
            let title = match telemetry.status {
                RuntimeStatus::ModelsMissing => "ONNX Models Missing",
                RuntimeStatus::VisionError => "Vision Pipeline Error",
                RuntimeStatus::CameraError if !telemetry.paused => "Reconnecting Camera...",
                _ => "Camera Unavailable",
            };
            let dot_col = status_color(telemetry.status);
            painter.circle_filled(Pos2::new(center.x, center.y - 26.0), 4.0, dot_col);
            painter.text(
                Pos2::new(center.x, center.y - 6.0),
                Align2::CENTER_CENTER,
                title,
                semibold_font(15.5),
                TEXT_PRIMARY,
            );
            let detail = if telemetry.status_detail.is_empty() {
                "Check camera device or model files in assets/models/"
            } else {
                &telemetry.status_detail
            };
            let wrap_width = (rect.width() - 48.0).max(120.0);
            let mut job = egui::text::LayoutJob::simple(
                detail.to_owned(),
                egui::FontId::proportional(12.0),
                TEXT_MUTED,
                wrap_width,
            );
            job.halign = egui::Align::Center;
            let galley = painter.fonts_mut(|f| f.layout_job(job));
            painter.galley(Pos2::new(center.x, center.y + 8.0), galley, TEXT_MUTED);
        }
        RuntimeStatus::Paused => {
            draw_paused_copy(painter, center);
        }
        RuntimeStatus::Stopped => {
            painter.text(
                center,
                Align2::CENTER_CENTER,
                "Stopped cleanly",
                semibold_font(15.0),
                TEXT_MUTED,
            );
        }
        _ if telemetry.paused => {
            draw_paused_copy(painter, center);
        }
        _ if !preview_active => {
            painter.text(
                Pos2::new(center.x, center.y - 8.0),
                Align2::CENTER_CENTER,
                "Preview Paused",
                semibold_font(15.0),
                TEXT_PRIMARY,
            );
            painter.text(
                Pos2::new(center.x, center.y + 14.0),
                Align2::CENTER_CENTER,
                "Enable Live Preview to view camera feed",
                egui::FontId::proportional(12.0),
                TEXT_MUTED,
            );
        }
        _ => {
            painter.text(
                center,
                Align2::CENTER_CENTER,
                "Waiting for camera frame...",
                egui::FontId::proportional(13.5),
                TEXT_MUTED,
            );
        }
    }
}

fn draw_paused_copy(painter: &egui::Painter, center: Pos2) {
    painter.text(
        Pos2::new(center.x, center.y - 9.0),
        Align2::CENTER_CENTER,
        "Control Paused",
        semibold_font(16.0),
        TEXT_PRIMARY,
    );
    painter.text(
        Pos2::new(center.x, center.y + 13.0),
        Align2::CENTER_CENTER,
        "Press Resume or Ctrl+Shift+Alt+A",
        egui::FontId::proportional(12.0),
        TEXT_MUTED,
    );
}

#[must_use]
pub(crate) fn fit_aspect_rect(container: Rect, aspect: f32) -> Rect {
    let safe_aspect = if aspect.is_finite() && aspect > 0.05 {
        aspect
    } else {
        4.0 / 3.0
    };
    let cw = container.width().max(1.0);
    let ch = container.height().max(1.0);
    let (w, h) = if cw / ch > safe_aspect {
        let h = ch;
        (h * safe_aspect, h)
    } else {
        let w = cw;
        (w, w / safe_aspect)
    };
    Rect::from_center_size(container.center(), egui::vec2(w, h))
}

pub(crate) fn mirror_rgb24_horizontal(src: &[u8], width: usize, height: usize, dst: &mut Vec<u8>) {
    dst.resize(src.len(), 0);
    let row_bytes = width * 3;
    for y in 0..height {
        let src_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            let s = (width - 1 - x) * 3;
            let d = x * 3;
            dst_row[d] = src_row[s];
            dst_row[d + 1] = src_row[s + 1];
            dst_row[d + 2] = src_row[s + 2];
        }
    }
}

fn armed_swipe_visual(state: GestureState) -> Option<(usize, Color32)> {
    match state {
        GestureState::PinkySwipeArmed => Some((PINKY_TIP, ACCENT_WHITE)),
        GestureState::IndexSwipeArmed => Some((INDEX_TIP, BADGE_TEXT)),
        _ => None,
    }
}

fn swipe_box_bounds_for_aspect(origin: Vec2, aspect: f32) -> [f32; 4] {
    let safe_aspect = aspect.clamp(0.5, 3.0);
    let half_x = SWIPE_BOX_RADIUS / safe_aspect;
    let half_y = SWIPE_BOX_RADIUS;
    [
        (origin.x - half_x).clamp(0.0, 1.0),
        (origin.y - half_y).clamp(0.0, 1.0),
        (origin.x + half_x).clamp(0.0, 1.0),
        (origin.y + half_y).clamp(0.0, 1.0),
    ]
}

#[cfg(test)]
fn swipe_box_bounds(origin: Vec2) -> [f32; 4] {
    swipe_box_bounds_for_aspect(origin, 1.0)
}

fn norm_rect_to_screen(video_rect: Rect, bounds: [f32; 4]) -> Rect {
    let [x0, y0, x1, y1] = bounds;
    Rect::from_min_max(
        Pos2::new(
            video_rect.left() + x0 * video_rect.width(),
            video_rect.top() + y0 * video_rect.height(),
        ),
        Pos2::new(
            video_rect.left() + x1 * video_rect.width(),
            video_rect.top() + y1 * video_rect.height(),
        ),
    )
}

pub(crate) fn draw_dashed_rect(painter: &egui::Painter, rect: Rect, stroke: Stroke) {
    let edges = [
        (rect.left_top(), rect.right_top()),
        (rect.right_top(), rect.right_bottom()),
        (rect.right_bottom(), rect.left_bottom()),
        (rect.left_bottom(), rect.left_top()),
    ];
    for (a, b) in edges {
        let delta = b - a;
        let len = delta.length();
        if len < 1.0 {
            continue;
        }
        let dir = delta / len;
        let mut t = 0.0;
        let dash = 8.0;
        let gap = 5.0;
        while t < len {
            let t_end = (t + dash).min(len);
            painter.line_segment([a + dir * t, a + dir * t_end], stroke);
            t += dash + gap;
        }
    }
}

fn index_pinch_ring_stroke(
    lm: &HandLandmarks,
    config: &AppConfig,
    gesture_state: GestureState,
) -> Stroke {
    let active_left = matches!(
        gesture_state,
        GestureState::LeftPinchPending | GestureState::LeftDragging
    );
    let pinch = lm.pinch_ratios();
    let effective_idx = if config.gestures.tilt_pinch_assist {
        lm.tilt_assisted_left_pinch_ratio_for_state(
            lm.finger_extension_ratios(),
            pinch.middle,
            config.gestures.pinch_enter_ratio,
            config.gestures.pinch_exit_ratio,
            active_left,
        )
    } else {
        pinch.index
    };
    if active_left || effective_idx < config.gestures.pinch_enter_ratio {
        Stroke::new(2.2, ACCENT_WHITE)
    } else if effective_idx < config.gestures.pinch_exit_ratio {
        Stroke::new(1.8, BADGE_TEXT)
    } else {
        Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 160))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_rgb24_row_flips_pixels_horizontally() {
        let src = vec![10, 20, 30, 40, 50, 60]; // 2x1 RGB
        let mut dst = Vec::new();
        mirror_rgb24_horizontal(&src, 2, 1, &mut dst);
        assert_eq!(dst, vec![40, 50, 60, 10, 20, 30]);
    }

    #[test]
    fn swipe_box_bounds_center_and_clamp_to_unit_space() {
        let centered = swipe_box_bounds(Vec2::new(0.50, 0.50));
        assert!((centered[0] - (0.50 - SWIPE_BOX_RADIUS)).abs() < 1e-6);
        assert!((centered[2] - (0.50 + SWIPE_BOX_RADIUS)).abs() < 1e-6);

        let corner = swipe_box_bounds(Vec2::new(0.03, 0.96));
        assert_eq!(corner[0], 0.0);
        assert_eq!(corner[3], 1.0);
        assert!((corner[2] - (0.03 + SWIPE_BOX_RADIUS)).abs() < 1e-6);

        assert_eq!(
            armed_swipe_visual(GestureState::PinkySwipeArmed),
            Some((PINKY_TIP, ACCENT_WHITE))
        );
        assert_eq!(
            armed_swipe_visual(GestureState::IndexSwipeArmed),
            Some((INDEX_TIP, BADGE_TEXT))
        );
        assert_eq!(armed_swipe_visual(GestureState::Tracking), None);

        // Pixel-space square check on 4:3 and 16:9 frames.
        for &(w, h) in &[(640.0_f32, 480.0_f32), (1280.0_f32, 720.0_f32)] {
            let vrect = Rect::from_min_size(Pos2::ZERO, egui::vec2(w, h));
            let srect = norm_rect_to_screen(
                vrect,
                swipe_box_bounds_for_aspect(Vec2::new(0.50, 0.50), w / h),
            );
            assert!(
                (srect.width() - srect.height()).abs() < 1e-3,
                "swipe box must be square on {w}x{h} (got {}x{})",
                srect.width(),
                srect.height()
            );
        }
    }

    #[test]
    fn fit_aspect_rect_preserves_aspect_without_cropping() {
        let wide = Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 400.0));
        let fit_4_3 = fit_aspect_rect(wide, 4.0 / 3.0);
        assert!(fit_4_3.width() <= wide.width() + 1e-3);
        assert!(fit_4_3.height() <= wide.height() + 1e-3);
        assert!(((fit_4_3.width() / fit_4_3.height()) - (4.0 / 3.0)).abs() < 1e-2);

        let tall = Rect::from_min_size(Pos2::ZERO, egui::vec2(300.0, 600.0));
        let fit_16_9 = fit_aspect_rect(tall, 16.0 / 9.0);
        assert!(fit_16_9.width() <= tall.width() + 1e-3);
        assert!(fit_16_9.height() <= tall.height() + 1e-3);
        assert!(((fit_16_9.width() / fit_16_9.height()) - (16.0 / 9.0)).abs() < 1e-2);
    }

    #[test]
    fn paused_stage_renders_clean_empty_state_without_dashed_zone() {
        let canvas = PreviewCanvas::default();
        let cfg = AppConfig::default();
        let snap = TelemetrySnapshot {
            status: RuntimeStatus::Paused,
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(640.0, 420.0));
            canvas.draw_stage(ui, &cfg, &snap, rect, true);
        });
        out.textures_delta.clear();
        let line_segments = out
            .shapes
            .iter()
            .filter(|s| matches!(s.shape, egui::Shape::LineSegment { .. }))
            .count();
        assert_eq!(
            line_segments, 0,
            "paused stage must not draw dashed active-zone lines over paused text"
        );
    }

    #[test]
    fn models_missing_empty_state_wraps_long_detail_within_stage_width() {
        let canvas = PreviewCanvas::default();
        let cfg = AppConfig::default();
        let long_detail = "Missing required ONNX model files in C:\\Users\\Example\\Airbornesis\\assets\\models: palm_detection_mediapipe_2023feb.onnx and handpose_estimation_mediapipe_2023feb.onnx. Run assets/models/download_models.ps1 to download and verify models before starting.";
        let snap = TelemetrySnapshot {
            status: RuntimeStatus::ModelsMissing,
            status_detail: long_detail.to_string(),
            paused: true,
            ..TelemetrySnapshot::default()
        };
        let ctx = egui::Context::default();
        let stage_rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(520.0, 360.0));
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            canvas.draw_stage(ui, &cfg, &snap, stage_rect, true);
        });
        out.textures_delta.clear();
        let detail_galley = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text().contains("Missing required ONNX") => {
                    Some(&t.galley)
                }
                _ => None,
            })
            .next()
            .expect("ModelsMissing stage must render status_detail");
        assert!(
            detail_galley.rows.len() > 1,
            "long ModelsMissing status_detail must wrap onto multiple lines"
        );
        assert!(
            detail_galley.rect.width() <= stage_rect.width() - 32.0,
            "wrapped status_detail ({:.1}) must stay inside stage width ({:.1})",
            detail_galley.rect.width(),
            stage_rect.width()
        );
    }

    #[test]
    fn pinch_ring_highlights_on_left_state_or_tilt_assist() {
        use airbornesis_core::Vec3;

        let mut cfg = AppConfig::default();
        cfg.gestures.tilt_pinch_assist = false;

        let mut lm = HandLandmarks {
            confidence: 0.96,
            ..Default::default()
        };
        lm.points[0] = Vec3::new(0.50, 0.70, 0.0);
        lm.points[9] = Vec3::new(0.50, 0.50, 0.0); // 0.20 scale
        lm.points[4] = Vec3::new(0.37, 0.44, 0.0);
        lm.points[6] = Vec3::new(0.45, 0.46, 0.0);
        lm.points[8] = Vec3::new(0.45, 0.44, 0.0); // xy_idx = 0.40 (> exit 0.38, < foreshortened 0.42)
        lm.points[12] = Vec3::new(0.50, 0.30, 0.0);
        lm.points[16] = Vec3::new(0.55, 0.33, 0.0);
        lm.points[20] = Vec3::new(0.60, 0.38, 0.0);

        let mut wp = [Vec3::ZERO; 21];
        wp[0] = Vec3::new(0.0, 0.05, 0.0);
        wp[9] = Vec3::new(0.0, -0.05, 0.0);
        wp[4] = Vec3::new(0.0, 0.0, 0.0);
        wp[8] = Vec3::new(0.022, 0.0, 0.0); // wp.index = 0.22 < 0.28
        wp[12] = Vec3::new(0.09, -0.08, 0.0);
        lm.world_points = Some(wp);

        // Tracking + assist disabled -> raw 0.45 > exit -> muted ring.
        let muted = index_pinch_ring_stroke(&lm, &cfg, GestureState::Tracking);
        assert_eq!(muted.width, 1.5);

        // Active calibrated Left click/drag state -> solid ACCENT_WHITE ring regardless of raw ratio.
        let calibrated_left = index_pinch_ring_stroke(&lm, &cfg, GestureState::LeftDragging);
        assert_eq!(calibrated_left, Stroke::new(2.2, ACCENT_WHITE));

        // Heuristic tilt_pinch_assist enabled -> solid ACCENT_WHITE ring even in Tracking.
        cfg.gestures.tilt_pinch_assist = true;
        let tilt_left = index_pinch_ring_stroke(&lm, &cfg, GestureState::Tracking);
        assert_eq!(tilt_left, Stroke::new(2.2, ACCENT_WHITE));
    }
}

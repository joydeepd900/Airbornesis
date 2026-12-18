use std::f32::consts::TAU;

use airbornesis_core::{
    AppConfig, PointerMode, SwipeHorizontalAction, SwipeVerticalAction, TelemetrySnapshot,
};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2};

use crate::theme::{
    ACCENT_WHITE, BADGE_BG, BADGE_TEXT, BG_STAGE, BG_SURFACE, BORDER_HAIRLINE, BORDER_ROW,
    INK_DARK, STATUS_ACTIVE, STATUS_PAUSED, TEXT_MUTED, TEXT_PRIMARY, semibold_font,
};
use crate::widgets::{bento_card, page_header};

#[derive(Clone, Copy)]
enum AnimatedGesture {
    MoveCursor,
    FistClutch,
    LeftClick,
    LeftDrag,
    RightMiddleClick,
    Scroll2D,
    PinchZoom,
    PinkySwipe,
    IndexSwipe,
    SafetyRelease,
}

struct GestureCardSpec {
    kind: AnimatedGesture,
    title: String,
    badge: &'static str,
    description: String,
}

impl GestureCardSpec {
    fn new(
        kind: AnimatedGesture,
        title: impl Into<String>,
        badge: &'static str,
        description: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            title: title.into(),
            badge,
            description: description.into(),
        }
    }
}

#[derive(Clone, Copy)]
struct HandShape {
    offset: Vec2,
    scale: f32,
    tilt_rad: f32,
    alpha: f32,
    /// `[Index, Middle, Ring, Pinky]` curl amounts: `0.0` straight .. `1.0` tightly curled.
    curls: [f32; 4],
    /// Thumb curl inward (`0.0` relaxed out .. `1.0` across/pinching).
    thumb_curl: f32,
    /// Thumb-index spread (`-0.3` tight pinch .. `+0.5` wide zoom V-spread).
    thumb_spread: f32,
    /// Optional pinch contact overrides `(finger_idx: 1..=4, strength 0..=1)` pulling tips together.
    pinch_target: Option<(usize, f32)>,
    /// Index-middle V spread (`0.0` together .. `1.0` V apart).
    v_spread: f32,
}

impl Default for HandShape {
    fn default() -> Self {
        Self {
            offset: Vec2::ZERO,
            scale: 1.0,
            tilt_rad: 0.0,
            alpha: 1.0,
            curls: [0.0; 4],
            thumb_curl: 0.0,
            thumb_spread: 0.0,
            pinch_target: None,
            v_spread: 0.0,
        }
    }
}

pub fn show(ui: &mut egui::Ui, config: &AppConfig, telemetry: &TelemetrySnapshot) {
    page_header(
        ui,
        "User Guide",
        Some(
            "Hold one open hand ~40–70 cm in front of your webcam with good front lighting. Animations below loop live.",
        ),
    );
    ui.add_space(12.0);

    let time_s = ui.input(|i| i.time);
    let sync_active = config.gestures.sync_touchpad_swipes && telemetry.touchpad_sync.supported;
    let (pinky_enabled, pinky_h, pinky_v) = config
        .gestures
        .effective_pinky_bank(&telemetry.touchpad_sync);
    let (index_enabled, index_h, index_v) = config
        .gestures
        .effective_index_bank(&telemetry.touchpad_sync);
    let pinky_summary = swipe_summary_labels(pinky_h, pinky_v);
    let index_summary = swipe_summary_labels(index_h, index_v);
    let pinky_status = swipe_status_suffix(pinky_enabled, sync_active);
    let index_status = swipe_status_suffix(index_enabled, sync_active);
    let (pinky_role, index_role) = if config.gestures.swap_swipe_fingers {
        ("4-Finger", "3-Finger")
    } else {
        ("3-Finger", "4-Finger")
    };

    let avail_w = ui.available_width().max(320.0);
    let cols = if avail_w >= 620.0 { 2 } else { 1 };
    let gap = 14.0;
    let card_w = ((avail_w - gap * (cols - 1) as f32) / cols as f32).max(260.0);

    let cards = [
        GestureCardSpec::new(
            AnimatedGesture::MoveCursor,
            "1. Move Cursor",
            "OPEN PALM",
            format!(
                "Keep >= 2 fingers open and relaxed (0–1 fingers pauses cursor motion cleanly). Moving your palm moves the pointer ({}).",
                match config.pointer.mode {
                    PointerMode::Relative => "Relative Touchpad mode",
                    PointerMode::Absolute => "Absolute Box mode",
                }
            ),
        ),
        GestureCardSpec::new(
            AnimatedGesture::FistClutch,
            "2. Clutch / Pause Move",
            "CLOSED FIST",
            "Curl all 4 fingers into a fist (~50 ms) to freeze the cursor and recenter your arm cleanly.",
        ),
        GestureCardSpec::new(
            AnimatedGesture::LeftClick,
            "3. Left Click",
            "QUICK PINCH",
            format!(
                "Pinch Thumb + Index together (tip or side of index tip works even with slight tilt) and release before {} ms. Automatically rewinds micro-drift and snaps fast double-clicks.",
                config.pointer.drag_hold_ms
            ),
        ),
        GestureCardSpec::new(
            AnimatedGesture::LeftDrag,
            "4. Left Drag (Click & Hold)",
            "HOLD PINCH",
            format!(
                "Hold Thumb + Index pinch >= {} ms (or move while pinched) to drag windows or text, then release.",
                config.pointer.drag_hold_ms
            ),
        ),
        GestureCardSpec::new(
            AnimatedGesture::RightMiddleClick,
            "5. Right & Middle Click",
            "MIDDLE / RING PINCH",
            "Quick Thumb + Middle pinch (< 450 ms) emits Right Click; Thumb + Ring emits Middle Click. Holding cancels safely.",
        ),
        GestureCardSpec::new(
            AnimatedGesture::Scroll2D,
            "6. 2D Scroll & Brake",
            "INDEX + MIDDLE",
            "Raise Index + Middle together (Ring & Pinky curled; thumb relaxed or tucked) and glide. Open all 4 fingers or clench a Fist to brake inertia immediately.",
        ),
        GestureCardSpec::new(
            AnimatedGesture::PinchZoom,
            "7. Pinch Zoom (Ctrl + Wheel)",
            "V-SPREAD ZOOM",
            "Spread Thumb, Index, and Middle into a V (Ring & Pinky curled), then widen or close Thumb–Index span.",
        ),
        GestureCardSpec::new(
            AnimatedGesture::PinkySwipe,
            format!("8. {pinky_role} Pinky Swipes"),
            "PINKY BOX",
            format!(
                "Raise only Pinky, hold 75 ms to lock the dashed box around Pinky tip, then push/glide{pinky_status}. H: {} | V: {}.",
                pinky_summary.0, pinky_summary.1,
            ),
        ),
        GestureCardSpec::new(
            AnimatedGesture::IndexSwipe,
            format!("9. {index_role} Index Swipes"),
            "INDEX BOX",
            format!(
                "Raise only Index (curl Middle/Ring/Pinky), hold 75 ms for the dashed box around Index tip{index_status}. H: {} | V: {}.",
                index_summary.0, index_summary.1,
            ),
        ),
        GestureCardSpec::new(
            AnimatedGesture::SafetyRelease,
            "10. Fail-Safe Auto Release",
            "SAFETY",
            "Moving your hand out of view (>= 3 frames), pausing, or hitting Ctrl+C releases all held buttons/keys.",
        ),
    ];

    egui::Grid::new("guide_cards_grid")
        .num_columns(cols)
        .spacing([gap, gap])
        .show(ui, |ui| {
            for (idx, spec) in cards.iter().enumerate() {
                ui.allocate_ui_with_layout(
                    egui::vec2(card_w, 268.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_min_width(card_w);
                        ui.set_max_width(card_w);
                        draw_gesture_card(ui, spec, card_w, time_s);
                    },
                );
                if (idx + 1) % cols == 0 {
                    ui.end_row();
                }
            }
        });

    ui.add_space(14.0);
    let _ = bento_card(
        ui,
        "Shortcuts, Tray & Quick Controls",
        Some("Global kill-switch and tray interactions"),
        None,
        |ui| {
            egui::Grid::new("guide_controls_summary")
                .num_columns(2)
                .spacing([18.0, 8.0])
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Global Pause Hotkey")
                            .font(semibold_font(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{} (toggles spatial control anywhere; Wayland uses compositor shortcut or tray menu)",
                                config.general.toggle_hotkey
                            ))
                            .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("System Tray Icon")
                            .font(semibold_font(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "Shows the Airbornesis logo; hover or right-click to view live Active / Standby / Paused status",
                            )
                            .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Pointer Modes")
                            .font(semibold_font(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "Relative Touchpad moves smoothly like a laptop trackpad; Absolute Box maps your Comfort Box 1:1 to screen",
                            )
                            .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Tray Actions")
                            .font(semibold_font(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "Left-click tray icon to reopen Dashboard; right-click for Pause/Resume, Mode switch, Calibration, or Quit",
                            )
                            .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );
                    ui.end_row();
                });
        },
    );
}

fn draw_gesture_card(ui: &mut egui::Ui, spec: &GestureCardSpec, card_w: f32, time_s: f64) {
    egui::Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(16.0)
        .show(ui, |ui| {
            let inner_w = (card_w - 32.0).max(180.0);
            ui.set_width(inner_w);
            ui.horizontal(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2((inner_w - 118.0).max(100.0), 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&spec.title)
                                    .font(semibold_font(14.5))
                                    .color(TEXT_PRIMARY),
                            )
                            .wrap(),
                        );
                    },
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::Frame::new()
                        .fill(BADGE_BG)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(spec.badge)
                                    .font(semibold_font(10.0))
                                    .color(BADGE_TEXT),
                            );
                        });
                });
            });
            ui.add_space(8.0);

            let canvas_w = ui.available_width().max(200.0);
            let (rect, _) =
                ui.allocate_exact_size(egui::vec2(canvas_w, 114.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(12), BG_STAGE);
            painter.rect_stroke(
                rect,
                CornerRadius::same(12),
                Stroke::new(1.0, BORDER_ROW),
                egui::StrokeKind::Inside,
            );

            render_animation(&painter, rect, spec.kind, time_s);

            ui.add_space(8.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&spec.description)
                        .size(12.0)
                        .color(TEXT_MUTED),
                )
                .wrap(),
            );
        });
}

fn render_animation(painter: &egui::Painter, rect: Rect, kind: AnimatedGesture, time_s: f64) {
    let hand_center = Pos2::new(rect.left() + rect.width() * 0.34, rect.center().y + 12.0);
    let gizmo_center = Pos2::new(rect.left() + rect.width() * 0.75, rect.center().y);

    match kind {
        AnimatedGesture::MoveCursor => {
            let phase = ((time_s * 0.45) % 1.0) as f32;
            let theta = phase * TAU;
            let delta = Vec2::new(theta.cos() * 20.0, (theta * 2.0).sin() * 10.0);
            let shape = HandShape {
                offset: delta,
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            let c_pos = gizmo_center + Vec2::new(delta.x * 1.15, delta.y * 1.15);
            painter.circle_stroke(gizmo_center, 28.0, Stroke::new(1.0, BORDER_HAIRLINE));
            draw_cursor_icon(painter, c_pos, ACCENT_WHITE);
            painter.text(
                Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                Align2::CENTER_CENTER,
                "Smooth Cursor",
                FontId::proportional(11.0),
                TEXT_MUTED,
            );
        }
        AnimatedGesture::FistClutch => {
            let cycle = ((time_s * 0.35) % 1.0) as f32;
            let fist_t = ping_pong_hold(cycle, 0.15, 0.72, 0.12);
            let slide_x = if cycle > 0.25 && cycle < 0.75 {
                let s = ((cycle - 0.25) / 0.50).clamp(0.0, 1.0);
                (s - 0.5) * 28.0
            } else {
                0.0
            };
            let shape = HandShape {
                offset: Vec2::new(slide_x, 0.0),
                curls: [fist_t; 4],
                thumb_curl: fist_t * 0.85,
                ..HandShape::default()
            };
            let bone_col = if fist_t > 0.7 {
                BADGE_TEXT
            } else {
                ACCENT_WHITE
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, bone_col);

            painter.circle_stroke(
                gizmo_center,
                20.0,
                Stroke::new(
                    1.5,
                    if fist_t > 0.7 {
                        STATUS_PAUSED
                    } else {
                        BORDER_HAIRLINE
                    },
                ),
            );
            draw_cursor_icon(
                painter,
                gizmo_center,
                if fist_t > 0.7 {
                    TEXT_MUTED
                } else {
                    ACCENT_WHITE
                },
            );
            painter.text(
                Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                Align2::CENTER_CENTER,
                if fist_t > 0.7 {
                    "CLUTCH FROZEN"
                } else {
                    "Open to Move"
                },
                FontId::proportional(11.0),
                if fist_t > 0.7 {
                    STATUS_PAUSED
                } else {
                    TEXT_MUTED
                },
            );
        }
        AnimatedGesture::LeftClick => {
            let cycle = ((time_s * 0.55) % 1.0) as f32;
            let pinch_t = ping_pong_hold(cycle, 0.30, 0.52, 0.12);
            let shape = HandShape {
                curls: [0.18 * pinch_t, 0.05, 0.08, 0.10],
                pinch_target: Some((1, pinch_t)),
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            draw_cursor_icon(painter, gizmo_center + Vec2::new(-6.0, -4.0), TEXT_PRIMARY);
            if pinch_t > 0.6 {
                let r = 8.0 + ((cycle - 0.32).max(0.0) * 70.0).min(18.0);
                painter.circle_stroke(gizmo_center, r, Stroke::new(1.8, ACCENT_WHITE));
                painter.text(
                    Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                    Align2::CENTER_CENTER,
                    "LEFT CLICK",
                    semibold_font(11.0),
                    STATUS_ACTIVE,
                );
            } else {
                painter.text(
                    Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                    Align2::CENTER_CENTER,
                    "Tap Thumb + Index",
                    FontId::proportional(11.0),
                    TEXT_MUTED,
                );
            }
        }
        AnimatedGesture::LeftDrag => {
            let cycle = ((time_s * 0.32) % 1.0) as f32;
            let pinch_t = ping_pong_hold(cycle, 0.10, 0.85, 0.08);
            let hold_prog = ((cycle - 0.15) / 0.25).clamp(0.0, 1.0);
            let drag_t = ((cycle - 0.40) / 0.42).clamp(0.0, 1.0);
            let dx = if cycle < 0.88 {
                (drag_t - 0.5) * 28.0
            } else {
                0.0
            };
            let shape = HandShape {
                offset: Vec2::new(dx * 0.65, 0.0),
                curls: [0.18 * pinch_t, 0.08, 0.10, 0.12],
                pinch_target: Some((1, pinch_t)),
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            let box_center = gizmo_center + Vec2::new(dx * 0.85, 0.0);
            let box_rect = Rect::from_center_size(box_center, egui::vec2(26.0, 20.0));
            painter.rect(
                box_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(255, 255, 255, if drag_t > 0.0 { 40 } else { 15 }),
                Stroke::new(
                    1.5,
                    if hold_prog >= 1.0 {
                        ACCENT_WHITE
                    } else {
                        TEXT_MUTED
                    },
                ),
                egui::StrokeKind::Inside,
            );
            draw_cursor_icon(painter, box_center, TEXT_PRIMARY);
            let (msg, msg_col) = if hold_prog < 1.0 && pinch_t > 0.5 {
                ("Holding...", TEXT_MUTED)
            } else if pinch_t > 0.5 {
                ("DRAGGING", STATUS_ACTIVE)
            } else {
                ("Hold → Drag", TEXT_MUTED)
            };
            painter.text(
                Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                Align2::CENTER_CENTER,
                msg,
                FontId::proportional(11.0),
                msg_col,
            );
        }
        AnimatedGesture::RightMiddleClick => {
            let cycle = ((time_s * 0.38) % 1.0) as f32;
            let is_right = cycle < 0.5;
            let local = if is_right {
                cycle * 2.0
            } else {
                (cycle - 0.5) * 2.0
            };
            let pinch_t = ping_pong_hold(local, 0.30, 0.52, 0.12);
            let target = if is_right { 2 } else { 3 };
            let mut curls = [0.05, 0.05, 0.08, 0.08];
            curls[target - 1] = 0.24 * pinch_t;
            let shape = HandShape {
                curls,
                pinch_target: Some((target, pinch_t)),
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            draw_cursor_icon(painter, gizmo_center + Vec2::new(-6.0, -4.0), TEXT_PRIMARY);
            if pinch_t > 0.6 {
                let r = 8.0 + ((local - 0.32).max(0.0) * 70.0).min(18.0);
                painter.circle_stroke(gizmo_center, r, Stroke::new(1.8, ACCENT_WHITE));
                painter.text(
                    Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                    Align2::CENTER_CENTER,
                    if is_right {
                        "RIGHT CLICK"
                    } else {
                        "MIDDLE CLICK"
                    },
                    semibold_font(11.0),
                    STATUS_ACTIVE,
                );
            } else {
                painter.text(
                    Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                    Align2::CENTER_CENTER,
                    if is_right {
                        "Tap Thumb + Middle"
                    } else {
                        "Tap Thumb + Ring"
                    },
                    FontId::proportional(11.0),
                    TEXT_MUTED,
                );
            }
        }
        AnimatedGesture::Scroll2D => {
            let cycle = ((time_s * 0.42) % 1.0) as f32;
            let brake_t =
                smooth_step_range(cycle, 0.72, 0.85) - smooth_step_range(cycle, 0.94, 1.0);
            let dy = if cycle < 0.72 {
                (cycle * TAU * 1.4).sin() * 14.0
            } else {
                0.0
            };
            let shape = HandShape {
                offset: Vec2::new(0.0, dy),
                curls: [0.0, 0.0, 0.92 * (1.0 - brake_t), 0.95 * (1.0 - brake_t)],
                thumb_curl: 0.45 * (1.0 - brake_t),
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            let bar_bg = Rect::from_center_size(gizmo_center, egui::vec2(14.0, 56.0));
            painter.rect(
                bar_bg,
                CornerRadius::same(7),
                BG_SURFACE,
                Stroke::new(1.0, BORDER_HAIRLINE),
                egui::StrokeKind::Inside,
            );
            let thumb = Rect::from_center_size(
                gizmo_center + Vec2::new(0.0, dy * 1.1),
                egui::vec2(10.0, 18.0),
            );
            painter.rect_filled(thumb, CornerRadius::same(5), ACCENT_WHITE);
            painter.text(
                Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                Align2::CENTER_CENTER,
                if brake_t > 0.5 {
                    "OPEN PALM BRAKE"
                } else {
                    "2D Smooth Scroll"
                },
                FontId::proportional(10.5),
                if brake_t > 0.5 {
                    STATUS_ACTIVE
                } else {
                    TEXT_MUTED
                },
            );
        }
        AnimatedGesture::PinchZoom => {
            let phase = ((time_s * 0.45) % 1.0) as f32;
            let wave = 0.5 - 0.5 * (phase * TAU).cos();
            let shape = HandShape {
                curls: [0.0, 0.0, 0.92, 0.95],
                v_spread: 0.65,
                thumb_spread: -0.15 + wave * 0.58,
                ..HandShape::default()
            };
            draw_hand_skeleton(painter, hand_center, 24.0, shape, ACCENT_WHITE);

            let box_sz = 20.0 + wave * 24.0;
            let zoom_rect = Rect::from_center_size(gizmo_center, egui::vec2(box_sz, box_sz));
            painter.rect(
                zoom_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(255, 255, 255, 24),
                Stroke::new(1.5, ACCENT_WHITE),
                egui::StrokeKind::Inside,
            );
            let pct = (80.0 + wave * 60.0).round() as i32;
            painter.text(
                Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
                Align2::CENTER_CENTER,
                format!("Zoom {pct}%"),
                FontId::proportional(11.0),
                TEXT_PRIMARY,
            );
        }
        AnimatedGesture::PinkySwipe => {
            draw_virtual_box_swipe(
                painter,
                rect,
                hand_center,
                gizmo_center,
                time_s,
                SwipeBoxAnimSpec {
                    tip_offset: Vec2::new(15.6, -21.2),
                    curls: [0.92, 0.92, 0.90, 0.0],
                    accent: ACCENT_WHITE,
                },
            );
        }
        AnimatedGesture::IndexSwipe => {
            draw_virtual_box_swipe(
                painter,
                rect,
                hand_center,
                gizmo_center,
                time_s,
                SwipeBoxAnimSpec {
                    tip_offset: Vec2::new(-11.3, -28.6),
                    curls: [0.0, 0.92, 0.92, 0.92],
                    accent: BADGE_TEXT,
                },
            );
        }
        AnimatedGesture::SafetyRelease => {
            let cycle = ((time_s * 0.40) % 1.0) as f32;
            let drift = smooth_step_range(cycle, 0.20, 0.65);
            let fade = 1.0 - drift;
            let shape = HandShape {
                offset: Vec2::new(drift * 36.0, 0.0),
                alpha: fade.max(0.15),
                curls: [0.2 * (1.0 - drift); 4],
                ..HandShape::default()
            };
            draw_hand_skeleton(
                painter,
                hand_center,
                24.0,
                shape,
                if drift > 0.6 {
                    TEXT_MUTED
                } else {
                    ACCENT_WHITE
                },
            );

            let released = drift > 0.6;
            let badge_col = if released { STATUS_ACTIVE } else { TEXT_MUTED };
            painter.circle_stroke(gizmo_center, 20.0, Stroke::new(1.5, badge_col));
            painter.text(
                gizmo_center,
                Align2::CENTER_CENTER,
                if released {
                    "SAFE\n0 Stuck"
                } else {
                    "Hand\nActive"
                },
                FontId::proportional(11.0),
                badge_col,
            );
        }
    }
}

fn draw_hand_skeleton(
    painter: &egui::Painter,
    center: Pos2,
    palm_s: f32,
    shape: HandShape,
    bone_color: Color32,
) {
    let s = palm_s * shape.scale;
    let c = center + shape.offset;
    let rot = |v: Vec2| -> Pos2 {
        let cos_t = shape.tilt_rad.cos();
        let sin_t = shape.tilt_rad.sin();
        Pos2::new(
            c.x + v.x * cos_t - v.y * sin_t,
            c.y + v.x * sin_t + v.y * cos_t,
        )
    };

    let alpha_u8 = (shape.alpha.clamp(0.0, 1.0) * 225.0) as u8;
    let stroke_col =
        Color32::from_rgba_unmultiplied(bone_color.r(), bone_color.g(), bone_color.b(), alpha_u8);
    let tip_col = Color32::from_rgba_unmultiplied(255, 255, 255, alpha_u8);
    let joint_col = Color32::from_rgba_unmultiplied(161, 161, 170, alpha_u8);

    let wrist = Vec2::new(0.0, 0.70 * s);
    let mcps = [
        Vec2::new(-0.34 * s, -0.25 * s),
        Vec2::new(-0.08 * s, -0.32 * s),
        Vec2::new(0.18 * s, -0.27 * s),
        Vec2::new(0.42 * s, -0.14 * s),
    ];

    let palm_pts = [wrist, mcps[0], mcps[1], mcps[2], mcps[3], wrist];
    for pair in palm_pts.windows(2) {
        painter.line_segment([rot(pair[0]), rot(pair[1])], Stroke::new(1.8, stroke_col));
    }
    painter.line_segment([rot(wrist), rot(mcps[1])], Stroke::new(1.3, stroke_col));
    painter.line_segment([rot(wrist), rot(mcps[2])], Stroke::new(1.3, stroke_col));

    let base_angles = [
        -0.14 - shape.v_spread * 0.28,
        -0.02 + shape.v_spread * 0.22,
        0.14,
        0.30,
    ];
    let lengths = [0.95 * s, 1.05 * s, 0.96 * s, 0.78 * s];

    let mut finger_tips = [Vec2::ZERO; 4];
    let mut finger_pips = [Vec2::ZERO; 4];

    for i in 0..4 {
        let dir = Vec2::new(base_angles[i].sin(), -base_angles[i].cos());
        let curl = shape.curls[i].clamp(0.0, 1.0);
        let pip_len = lengths[i] * (0.48 - 0.16 * curl);
        let pip = mcps[i] + dir * pip_len + Vec2::new(0.0, curl * 0.14 * s);
        let tip_unpinched =
            mcps[i] + dir * (lengths[i] * (1.0 - 0.95 * curl)) + Vec2::new(0.0, curl * 0.68 * s);
        finger_pips[i] = pip;
        finger_tips[i] = tip_unpinched;
    }

    let thumb_cmc = wrist + Vec2::new(-0.30 * s, -0.22 * s);
    let thumb_mcp = wrist + Vec2::new(-0.56 * s, -0.48 * s);
    let mut thumb_tip = thumb_mcp
        + Vec2::new(
            (-0.46 - shape.thumb_spread * 0.55 + shape.thumb_curl * 0.85) * s,
            (-0.52 - shape.thumb_spread * 0.25 + shape.thumb_curl * 0.28) * s,
        );

    if let Some((target_finger, strength)) = shape.pinch_target
        && (1..=4).contains(&target_finger)
    {
        let idx = target_finger - 1;
        let meet = (thumb_tip + finger_tips[idx]) * 0.5;
        thumb_tip += (meet - thumb_tip) * strength;
        finger_tips[idx] += (meet - finger_tips[idx]) * strength;
    }

    for i in 0..4 {
        painter.line_segment(
            [rot(mcps[i]), rot(finger_pips[i])],
            Stroke::new(2.0, stroke_col),
        );
        painter.line_segment(
            [rot(finger_pips[i]), rot(finger_tips[i])],
            Stroke::new(2.0, stroke_col),
        );
        painter.circle_filled(rot(mcps[i]), 2.2, joint_col);
        painter.circle_filled(rot(finger_pips[i]), 2.2, joint_col);
        painter.circle_filled(rot(finger_tips[i]), 3.2, tip_col);
    }

    painter.line_segment([rot(wrist), rot(thumb_cmc)], Stroke::new(2.0, stroke_col));
    painter.line_segment(
        [rot(thumb_cmc), rot(thumb_mcp)],
        Stroke::new(2.0, stroke_col),
    );
    painter.line_segment(
        [rot(thumb_mcp), rot(thumb_tip)],
        Stroke::new(2.0, stroke_col),
    );
    painter.circle_filled(rot(thumb_cmc), 2.2, joint_col);
    painter.circle_filled(rot(thumb_mcp), 2.2, joint_col);
    painter.circle_filled(rot(thumb_tip), 3.3, tip_col);

    let anchor = mcps[0] * 0.50 + mcps[1] * 0.35 + wrist * 0.15;
    painter.circle_filled(rot(wrist), 2.5, joint_col);
    painter.circle_filled(rot(anchor), 3.6, tip_col);
}

fn draw_cursor_icon(painter: &egui::Painter, tip: Pos2, color: Color32) {
    let pts = [
        tip,
        tip + Vec2::new(0.0, 14.0),
        tip + Vec2::new(4.0, 10.5),
        tip + Vec2::new(10.0, 10.5),
    ];
    painter.add(egui::Shape::convex_polygon(
        pts.to_vec(),
        color,
        Stroke::new(1.0, INK_DARK),
    ));
}

fn ping_pong_hold(cycle: f32, start: f32, end: f32, ramp: f32) -> f32 {
    if cycle < start - ramp || cycle > end + ramp {
        0.0
    } else if cycle < start {
        ((cycle - (start - ramp)) / ramp).clamp(0.0, 1.0)
    } else if cycle <= end {
        1.0
    } else {
        (1.0 - (cycle - end) / ramp).clamp(0.0, 1.0)
    }
}

fn smooth_step_range(x: f32, edge0: f32, edge1: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-4)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn swipe_summary_labels(
    horiz: SwipeHorizontalAction,
    vert: SwipeVerticalAction,
) -> (&'static str, &'static str) {
    let h = match horiz {
        SwipeHorizontalAction::AltTab => "Alt-Tab Window Switch",
        SwipeHorizontalAction::VirtualDesktop => "Virtual Desktops (Left Next / Right Prev)",
        SwipeHorizontalAction::MediaTracks => "Media Tracks (Left Prev / Right Next)",
        SwipeHorizontalAction::Disabled => "Disabled",
    };
    let v = match vert {
        SwipeVerticalAction::Overview => "Task View (Up) / Show Desktop (Down)",
        SwipeVerticalAction::WindowMaxMin => "Window Max (Up) / Restore-Min (Down)",
        SwipeVerticalAction::Volume => "Audio Volume (continuous glide)",
        SwipeVerticalAction::Disabled => "Disabled",
    };
    (h, v)
}

fn swipe_status_suffix(enabled: bool, sync_active: bool) -> &'static str {
    if !enabled {
        " (Off in Gestures)"
    } else if sync_active {
        " (Synced)"
    } else {
        ""
    }
}

struct SwipeBoxAnimSpec {
    tip_offset: Vec2,
    curls: [f32; 4],
    accent: Color32,
}

fn draw_virtual_box_swipe(
    painter: &egui::Painter,
    rect: Rect,
    hand_center: Pos2,
    gizmo_center: Pos2,
    time_s: f64,
    spec: SwipeBoxAnimSpec,
) {
    let cycle = ((time_s * 0.34) % 1.0) as f32;
    let is_horiz = cycle < 0.5;
    let local = if is_horiz {
        cycle * 2.0
    } else {
        (cycle - 0.5) * 2.0
    };
    let push = ((local - 0.28) / 0.52).clamp(0.0, 1.0);
    let ease = push * push * (3.0 - 2.0 * push);
    let armed = local >= 0.14;
    let offset = if is_horiz {
        Vec2::new(ease * 24.0, 0.0)
    } else {
        Vec2::new(0.0, -ease * 20.0)
    };

    let box_center = hand_center + spec.tip_offset;
    let anchor_box = Rect::from_center_size(box_center, egui::vec2(40.0, 36.0));
    let box_color = if armed {
        spec.accent
    } else {
        Color32::from_rgba_unmultiplied(spec.accent.r(), spec.accent.g(), spec.accent.b(), 110)
    };
    crate::preview::draw_dashed_rect(painter, anchor_box, Stroke::new(1.3, box_color));
    painter.circle_filled(box_center, 3.0, box_color);

    let shape = HandShape {
        offset,
        curls: spec.curls,
        thumb_curl: 0.55,
        ..HandShape::default()
    };
    draw_hand_skeleton(painter, hand_center, 24.0, shape, spec.accent);

    let card_shift = if is_horiz {
        Vec2::new((ease - 0.3) * 18.0, 0.0)
    } else {
        Vec2::new(0.0, (0.3 - ease) * 14.0)
    };
    let r1 = Rect::from_center_size(gizmo_center + card_shift, egui::vec2(28.0, 20.0));
    painter.rect(
        r1,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(spec.accent.r(), spec.accent.g(), spec.accent.b(), 30),
        Stroke::new(1.5, spec.accent),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(gizmo_center.x, rect.bottom() - 12.0),
        Align2::CENTER_CENTER,
        if is_horiz {
            "Push Left / Right Edge"
        } else {
            "Push Up / Down Edge"
        },
        FontId::proportional(11.0),
        TEXT_MUTED,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_renders_10_animated_cards_with_monochrome_copy() {
        let cfg = AppConfig::default();
        let snap = TelemetrySnapshot::default();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                time: Some(0.45),
                ..Default::default()
            },
            |ui| {
                show(ui, &cfg, &snap);
            },
        );
        out.textures_delta.clear();
        let texts: Vec<String> = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
                _ => None,
            })
            .collect();
        let joined = texts.join("\n");
        assert!(joined.contains("1. Move Cursor"));
        assert!(joined.contains("10. Fail-Safe Auto Release"));
        assert!(
            !joined.contains("amber box"),
            "stale amber box copy must be removed"
        );
        assert!(
            !joined.contains("violet box"),
            "stale violet box copy must be removed"
        );
        assert!(
            !joined.contains("Launch Calibration Wizard"),
            "duplicate Calibration Wizard button must be removed from Guide"
        );

        // At 800 px viewport (~708 px content width), Card 6 title and badge must not overlap.
        let narrow_ctx = egui::Context::default();
        let mut narrow_out = narrow_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(708.0, 1400.0))),
                time: Some(0.45),
                ..Default::default()
            },
            |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    show(ui, &cfg, &snap);
                });
            },
        );
        narrow_out.textures_delta.clear();
        let mut found_texts = Vec::new();
        fn collect_texts(shape: &egui::Shape, out: &mut Vec<(String, f32, f32)>) {
            match shape {
                egui::Shape::Text(t) => {
                    out.push((
                        t.galley.text().to_owned(),
                        t.pos.x,
                        t.pos.x + t.galley.rect.width(),
                    ));
                }
                egui::Shape::Vec(children) => {
                    for c in children {
                        collect_texts(c, out);
                    }
                }
                _ => {}
            }
        }
        for s in &narrow_out.shapes {
            collect_texts(&s.shape, &mut found_texts);
        }
        let title_right = found_texts
            .iter()
            .find(|(txt, _, _)| txt.starts_with("6. "))
            .map(|(_, _, r)| *r);
        let badge_left = found_texts
            .iter()
            .find(|(txt, _, _)| txt == "INDEX + MIDDLE")
            .map(|(_, l, _)| *l);
        let tr = title_right.unwrap_or_else(|| {
            panic!("Card 6 title must render; got texts: {found_texts:?}");
        });
        let bl = badge_left.expect("Card 6 badge must render");
        assert!(
            tr <= bl + 1.0,
            "Card 6 title right ({tr:.1}) must not overlap INDEX + MIDDLE badge left ({bl:.1})"
        );

        // Verify Card 5 Right & Middle Click uses the aligned ripple + bottom label animation.
        for &(t, expected) in &[(0.52_f64, "RIGHT CLICK"), (1.84_f64, "MIDDLE CLICK")] {
            let mut anim_out = narrow_ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(708.0, 1400.0))),
                    time: Some(t),
                    ..Default::default()
                },
                |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        show(ui, &cfg, &snap);
                    });
                },
            );
            anim_out.textures_delta.clear();
            let mut anim_texts = Vec::new();
            for s in &anim_out.shapes {
                collect_texts(&s.shape, &mut anim_texts);
            }
            assert!(
                anim_texts.iter().any(|(txt, _, _)| txt == expected),
                "Card 5 must display {expected} in LeftClick style at t={t}"
            );
        }
    }
}

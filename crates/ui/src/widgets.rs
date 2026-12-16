use std::ops::RangeInclusive;

use eframe::egui::{self, Align2, Color32, CornerRadius, Pos2, Rect, Response, Sense, Stroke};

use crate::theme::{
    ACCENT_WHITE, BG_STAGE, BG_SURFACE, BORDER_HAIRLINE, BORDER_ROW, CONTROL_FILL, CONTROL_HOVER,
    INK_DARK, STATUS_DESTRUCTIVE, STATUS_STANDBY, TEXT_MUTED, TEXT_PRIMARY, mono_font,
    semibold_font,
};

const TRACK_OFF_FILL: Color32 = Color32::from_rgb(0x23, 0x23, 0x29);
const TRACK_OFF_HOVER: Color32 = Color32::from_rgb(0x2B, 0x2B, 0x33);
const TRACK_OFF_STROKE: Color32 = Color32::from_rgb(0x32, 0x32, 0x3A);

pub fn page_header(ui: &mut egui::Ui, title: &str, subtitle: Option<&str>) {
    ui.label(
        egui::RichText::new(title)
            .font(semibold_font(22.0))
            .color(TEXT_PRIMARY),
    );
    if let Some(sub) = subtitle {
        ui.add_space(2.0);
        ui.label(egui::RichText::new(sub).size(11.5).color(TEXT_MUTED));
    }
}

pub fn status_dot(ui: &mut egui::Ui, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().circle_filled(rect.center(), 3.0, color);
    }
    resp
}

pub fn bento_grid_2col<S>(
    ui: &mut egui::Ui,
    gap: f32,
    state: &mut S,
    left: impl FnOnce(&mut egui::Ui, &mut S),
    right: impl FnOnce(&mut egui::Ui, &mut S),
) {
    let avail_w = ui.available_width().max(260.0);
    if avail_w < 600.0 {
        ui.vertical(|ui| {
            ui.set_width(avail_w);
            left(ui, state);
            ui.add_space(gap);
            right(ui, state);
        });
        return;
    }

    let col_w = ((avail_w - gap) * 0.5).floor().max(240.0);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.allocate_ui_with_layout(
            egui::vec2(col_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(col_w);
                left(ui, state);
            },
        );
        ui.add_space(gap);
        ui.allocate_ui_with_layout(
            egui::vec2(col_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(col_w);
                right(ui, state);
            },
        );
    });
}

pub fn bento_card(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    reset_label: Option<&str>,
    body: impl FnOnce(&mut egui::Ui),
) -> bool {
    let mut reset_clicked = false;
    let card_w = ui.available_width().max(200.0);
    egui::Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(18.0)
        .show(ui, |ui| {
            ui.set_width((card_w - 38.0).max(160.0));
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new(title)
                            .font(semibold_font(15.0))
                            .color(TEXT_PRIMARY),
                    );
                    if let Some(sub) = subtitle {
                        ui.label(egui::RichText::new(sub).size(11.5).color(TEXT_MUTED));
                    }
                });
                if let Some(reset_txt) = reset_label {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        reset_clicked = ghost_text_button(ui, reset_txt, false).clicked();
                    });
                }
            });
            ui.add_space(10.0);
            body(ui);
        });
    reset_clicked
}

pub fn ghost_text_button(ui: &mut egui::Ui, label: &str, destructive_hover: bool) -> Response {
    let font = egui::FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), TEXT_MUTED);
    let desired = galley.size() + egui::vec2(14.0, 8.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        if hovered {
            let fill = if destructive_hover {
                Color32::from_rgba_unmultiplied(
                    STATUS_DESTRUCTIVE.r(),
                    STATUS_DESTRUCTIVE.g(),
                    STATUS_DESTRUCTIVE.b(),
                    32,
                )
            } else {
                CONTROL_HOVER
            };
            ui.painter().rect_filled(rect, CornerRadius::same(8), fill);
        }
        let fg = if hovered {
            if destructive_hover {
                STATUS_DESTRUCTIVE
            } else {
                TEXT_PRIMARY
            }
        } else {
            TEXT_MUTED
        };
        ui.painter()
            .text(rect.center(), Align2::CENTER_CENTER, label, font, fg);
    }
    resp
}

pub fn setting_row(
    ui: &mut egui::Ui,
    label: &str,
    helper: Option<&str>,
    add_divider: bool,
    wide_control: bool,
    control: impl FnOnce(&mut egui::Ui),
) {
    setting_row_impl(ui, label, helper, add_divider, wide_control, 330.0, control);
}

pub fn setting_row_wide(
    ui: &mut egui::Ui,
    label: &str,
    helper: Option<&str>,
    add_divider: bool,
    control: impl FnOnce(&mut egui::Ui),
) {
    setting_row_impl(ui, label, helper, add_divider, true, 410.0, control);
}

fn setting_row_impl(
    ui: &mut egui::Ui,
    label: &str,
    helper: Option<&str>,
    add_divider: bool,
    wide_control: bool,
    stack_below_w: f32,
    control: impl FnOnce(&mut egui::Ui),
) {
    let avail_w = ui.available_width().max(160.0);
    let stack = wide_control && avail_w < stack_below_w;

    ui.add_space(4.0);
    if stack {
        ui.vertical(|ui| {
            ui.set_width(avail_w);
            setting_label_block(ui, label, helper, avail_w);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                control(ui);
            });
        });
    } else {
        let label_max_w = if wide_control {
            (avail_w * 0.44).max(115.0)
        } else {
            (avail_w - 56.0).max(120.0)
        };
        ui.horizontal(|ui| {
            ui.set_width(avail_w);
            ui.allocate_ui_with_layout(
                egui::vec2(label_max_w, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    setting_label_block(ui, label, helper, label_max_w);
                },
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                control(ui);
            });
        });
    }

    if add_divider {
        ui.add_space(6.0);
        let (div_rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, 1.0), Sense::hover());
        if ui.is_rect_visible(div_rect) {
            ui.painter().line_segment(
                [
                    Pos2::new(div_rect.left(), div_rect.center().y),
                    Pos2::new(div_rect.right(), div_rect.center().y),
                ],
                Stroke::new(1.0, BORDER_ROW),
            );
        }
        ui.add_space(2.0);
    } else {
        ui.add_space(2.0);
    }
}

fn setting_label_block(ui: &mut egui::Ui, label: &str, helper: Option<&str>, max_w: f32) {
    ui.set_max_width(max_w);
    ui.add(egui::Label::new(egui::RichText::new(label).size(13.5).color(TEXT_PRIMARY)).wrap());
    if let Some(sub) = helper {
        ui.add(egui::Label::new(egui::RichText::new(sub).size(11.5).color(TEXT_MUTED)).wrap());
    }
}

pub fn pill_toggle_switch(ui: &mut egui::Ui, on: &mut bool, a11y_label: &str) -> Response {
    let desired_size = egui::vec2(38.0, 20.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), *on, a11y_label)
    });

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
        let radius = 0.5 * rect.height();
        let off_fill = if response.hovered() {
            TRACK_OFF_HOVER
        } else {
            TRACK_OFF_FILL
        };
        let track_fill = Color32::from_rgb(
            lerp_u8(off_fill.r(), ACCENT_WHITE.r(), how_on),
            lerp_u8(off_fill.g(), ACCENT_WHITE.g(), how_on),
            lerp_u8(off_fill.b(), ACCENT_WHITE.b(), how_on),
        );
        let stroke = if *on || how_on > 0.5 {
            Stroke::NONE
        } else {
            Stroke::new(1.0, TRACK_OFF_STROKE)
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(radius.round() as u8),
            track_fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        let thumb_color = Color32::from_rgb(
            lerp_u8(STATUS_STANDBY.r(), INK_DARK.r(), how_on),
            lerp_u8(STATUS_STANDBY.g(), INK_DARK.g(), how_on),
            lerp_u8(STATUS_STANDBY.b(), INK_DARK.b(), how_on),
        );
        let pad = 3.0;
        let thumb_r = 7.0;
        let circle_x = egui::lerp(
            (rect.left() + pad + thumb_r)..=(rect.right() - pad - thumb_r),
            how_on,
        );
        ui.painter()
            .circle_filled(Pos2::new(circle_x, rect.center().y), thumb_r, thumb_color);
    }

    response
}

pub fn segmented_control_width(ui: &egui::Ui, labels: &[&str]) -> f32 {
    let mut w = 8.0_f32; // 3px inner margin * 2 + 1px stroke * 2
    for (idx, label) in labels.iter().enumerate() {
        let galley =
            ui.painter()
                .layout_no_wrap((*label).to_owned(), semibold_font(12.5), INK_DARK);
        w += galley.size().x + 18.0;
        if idx > 0 {
            w += 2.0;
        }
    }
    w
}

pub fn segmented_control<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(BG_STAGE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(3.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for &(val, label) in options {
                    let selected = *current == val;
                    let font = if selected {
                        semibold_font(12.5)
                    } else {
                        egui::FontId::proportional(12.5)
                    };
                    let text_color = if selected { INK_DARK } else { TEXT_MUTED };
                    let galley =
                        ui.painter()
                            .layout_no_wrap(label.to_owned(), font.clone(), text_color);
                    let seg_size = egui::vec2(galley.size().x + 18.0, 26.0);
                    let (seg_rect, resp) = ui.allocate_exact_size(seg_size, Sense::click());
                    if ui.is_rect_visible(seg_rect) {
                        let fill = if selected {
                            ACCENT_WHITE
                        } else if resp.hovered() {
                            CONTROL_FILL
                        } else {
                            Color32::TRANSPARENT
                        };
                        let fg = if selected {
                            INK_DARK
                        } else if resp.hovered() {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        };
                        ui.painter()
                            .rect_filled(seg_rect, CornerRadius::same(7), fill);
                        ui.painter().text(
                            seg_rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            font,
                            fg,
                        );
                    }
                    if resp.clicked() && !selected {
                        *current = val;
                        changed = true;
                    }
                }
            });
        });
    changed
}

pub fn minimal_slider_f32(
    ui: &mut egui::Ui,
    value: &mut f32,
    range: RangeInclusive<f32>,
    step: f32,
    decimals: usize,
    suffix: &str,
) -> bool {
    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-6);
    let clamped = if value.is_finite() {
        value.clamp(min, max)
    } else {
        min
    };
    let mut changed = (clamped - *value).abs() > 1e-9;
    *value = clamped;

    let norm_t = ((clamped - min) / span).clamp(0.0, 1.0);
    let readout = format!("{clamped:.decimals$}{suffix}");
    let (resp, new_t) = minimal_slider_track(ui, norm_t, &readout);

    if let Some(t) = new_t {
        let mut next = min + t * span;
        if step > 0.0 {
            next = min + ((next - min) / step).round() * step;
        }
        next = next.clamp(min, max);
        if (next - *value).abs() > 1e-6 {
            *value = next;
            changed = true;
        }
    } else if resp.has_focus() {
        let delta_steps = ui.input(|i| {
            i32::from(i.key_pressed(egui::Key::ArrowRight))
                - i32::from(i.key_pressed(egui::Key::ArrowLeft))
        });
        if delta_steps != 0 {
            let inc = if step > 0.0 { step } else { span / 50.0 };
            let next = (*value + delta_steps as f32 * inc).clamp(min, max);
            if (next - *value).abs() > 1e-6 {
                *value = next;
                changed = true;
            }
        }
    }

    changed
}

pub fn minimal_slider_u32(
    ui: &mut egui::Ui,
    value: &mut u32,
    range: RangeInclusive<u32>,
    suffix: &str,
) -> bool {
    let min = *range.start();
    let max = *range.end();
    let span = max.saturating_sub(min).max(1) as f32;
    let clamped = (*value).clamp(min, max);
    let mut changed = clamped != *value;
    *value = clamped;

    let norm_t = ((clamped - min) as f32 / span).clamp(0.0, 1.0);
    let readout = format!("{clamped}{suffix}");
    let (resp, new_t) = minimal_slider_track(ui, norm_t, &readout);

    if let Some(t) = new_t {
        let next = (min as f32 + t * span)
            .round()
            .clamp(min as f32, max as f32) as u32;
        if next != *value {
            *value = next;
            changed = true;
        }
    } else if resp.has_focus() {
        let delta = ui.input(|i| {
            i32::from(i.key_pressed(egui::Key::ArrowRight))
                - i32::from(i.key_pressed(egui::Key::ArrowLeft))
        });
        if delta != 0 {
            let next =
                (*value as i64 + i64::from(delta)).clamp(i64::from(min), i64::from(max)) as u32;
            if next != *value {
                *value = next;
                changed = true;
            }
        }
    }

    changed
}

fn minimal_slider_track(
    ui: &mut egui::Ui,
    norm_t: f32,
    value_text: &str,
) -> (Response, Option<f32>) {
    let mut new_t = None;
    let avail = ui.available_width();
    let readout_w = 56.0;
    let track_w = (avail - readout_w - 8.0).clamp(92.0, 138.0);
    let total_size = egui::vec2(track_w + 8.0 + readout_w, 22.0);
    let (row_rect, resp) = ui.allocate_exact_size(total_size, Sense::click_and_drag());

    let track_left = row_rect.left() + 6.0;
    let track_right = row_rect.left() + track_w - 6.0;
    let track_span = (track_right - track_left).max(1.0);
    let track_y = row_rect.center().y;

    if (resp.dragged() || resp.clicked())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        new_t = Some(((pos.x - track_left) / track_span).clamp(0.0, 1.0));
    }

    if ui.is_rect_visible(row_rect) {
        let display_t = new_t.unwrap_or(norm_t).clamp(0.0, 1.0);
        let painter = ui.painter();
        let bg_track = Rect::from_min_max(
            Pos2::new(track_left, track_y - 2.0),
            Pos2::new(track_right, track_y + 2.0),
        );
        painter.rect_filled(bg_track, CornerRadius::same(2), BORDER_HAIRLINE);

        let thumb_x = track_left + display_t * track_span;
        let fill_track = Rect::from_min_max(
            Pos2::new(track_left, track_y - 2.0),
            Pos2::new(thumb_x.max(track_left), track_y + 2.0),
        );
        painter.rect_filled(fill_track, CornerRadius::same(2), ACCENT_WHITE);

        let thumb_pos = Pos2::new(thumb_x, track_y);
        if resp.hovered() || resp.dragged() {
            painter.circle_filled(
                thumb_pos,
                8.5,
                Color32::from_rgba_unmultiplied(255, 255, 255, 36),
            );
        }
        painter.circle_filled(thumb_pos, 6.0, ACCENT_WHITE);

        painter.text(
            Pos2::new(row_rect.right(), track_y),
            Align2::RIGHT_CENTER,
            value_text,
            mono_font(12.0),
            TEXT_PRIMARY,
        );
    }

    (resp, new_t)
}

pub fn icon_button_36(
    ui: &mut egui::Ui,
    tooltip: &str,
    active: bool,
    draw_icon: impl FnOnce(&egui::Painter, Rect, Color32),
) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(36.0, 36.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let (fill, stroke, icon_col) = if active {
            (ACCENT_WHITE, Stroke::NONE, INK_DARK)
        } else if hovered {
            (
                CONTROL_HOVER,
                Stroke::new(1.0, Color32::from_rgb(0x3A, 0x3A, 0x44)),
                ACCENT_WHITE,
            )
        } else {
            (BG_SURFACE, Stroke::new(1.0, BORDER_HAIRLINE), TEXT_PRIMARY)
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(18),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        draw_icon(ui.painter(), rect.shrink(9.0), icon_col);
    }
    resp.on_hover_text(tooltip)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn click_input(pos: Pos2) -> egui::RawInput {
        egui::RawInput {
            events: vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        }
    }

    fn run_frame(
        ctx: &egui::Context,
        input: egui::RawInput,
        f: impl FnMut(&mut egui::Ui),
    ) -> egui::FullOutput {
        let mut out = ctx.run_ui(input, f);
        out.textures_delta.clear();
        out
    }

    #[test]
    fn pill_toggle_switch_flips_state_on_click() {
        let ctx = egui::Context::default();
        let mut enabled = false;
        let mut switch_center = Pos2::ZERO;

        let _ = run_frame(&ctx, egui::RawInput::default(), |ui| {
            let resp = pill_toggle_switch(ui, &mut enabled, "Enable feature");
            switch_center = resp.rect.center();
            assert_eq!(resp.rect.size(), egui::vec2(38.0, 20.0));
        });

        let _ = run_frame(&ctx, click_input(switch_center), |ui| {
            pill_toggle_switch(ui, &mut enabled, "Enable feature");
        });
        assert!(
            enabled,
            "clicking pill toggle switch must flip bool to true"
        );
    }

    #[test]
    fn segmented_control_updates_selection_on_click() {
        let ctx = egui::Context::default();
        let mut val = 1_u32;
        let mut target_pos = Pos2::ZERO;

        let _ = run_frame(&ctx, egui::RawInput::default(), |ui| {
            let resp = ui.horizontal(|ui| {
                segmented_control(ui, &mut val, &[(1, "First"), (2, "Second")]);
            });
            let r = resp.response.rect;
            target_pos = Pos2::new(r.right() - 18.0, r.center().y);
        });

        let mut changed = false;
        let _ = run_frame(&ctx, click_input(target_pos), |ui| {
            ui.horizontal(|ui| {
                changed = segmented_control(ui, &mut val, &[(1, "First"), (2, "Second")]);
            });
        });
        assert!(changed, "clicking second segment must return changed=true");
        assert_eq!(val, 2, "clicking second segment must update selection");
    }

    #[test]
    fn minimal_slider_clamps_and_renders_monochrome_track() {
        let ctx = egui::Context::default();
        let mut val = 5.0_f32;
        let out = run_frame(&ctx, egui::RawInput::default(), |ui| {
            minimal_slider_f32(ui, &mut val, 0.2..=3.0, 0.05, 2, "");
        });
        assert!((val - 3.0).abs() < 1e-6);
        assert!(!out.shapes.is_empty());
    }

    #[test]
    fn bento_card_and_setting_row_render_at_narrow_width_without_panic() {
        let ctx = egui::Context::default();
        let mut toggle = true;
        let mut slider = 15_u32;
        let mut reset_pos = Pos2::ZERO;

        let first = run_frame(&ctx, egui::RawInput::default(), |ui| {
            ui.set_max_width(320.0);
            bento_card(ui, "Tracking", Some("Subtle helper"), Some("Reset"), |ui| {
                setting_row(ui, "Enable", Some("Helper line"), true, false, |ui| {
                    pill_toggle_switch(ui, &mut toggle, "Enable");
                });
                setting_row(ui, "Lead", Some("0 to 25 ms"), false, true, |ui| {
                    minimal_slider_u32(ui, &mut slider, 0..=25, " ms");
                });
            });
            reset_pos = Pos2::new(ui.min_rect().right() - 32.0, ui.min_rect().top() + 30.0);
        });
        assert!(!first.shapes.is_empty());

        let mut reset_clicked = false;
        let _ = run_frame(&ctx, click_input(reset_pos), |ui| {
            ui.set_max_width(320.0);
            reset_clicked = bento_card(ui, "Tracking", None, Some("Reset"), |_| {});
        });
        assert!(
            reset_clicked,
            "clicking Reset ghost label in card header must return true"
        );
    }
}

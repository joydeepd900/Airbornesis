use std::sync::Arc;

use airbornesis_core::{GestureState, RuntimeStatus, TelemetrySnapshot};
use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Shadow, Stroke,
    TextStyle, Visuals,
};

const PLUS_JAKARTA_REGULAR: &[u8] =
    include_bytes!("../../../assets/fonts/PlusJakartaSans-Regular.ttf");
const PLUS_JAKARTA_SEMIBOLD: &[u8] =
    include_bytes!("../../../assets/fonts/PlusJakartaSans-SemiBold.ttf");
const JETBRAINS_MONO_REGULAR: &[u8] =
    include_bytes!("../../../assets/fonts/JetBrainsMono-Regular.ttf");

// Monochrome Floating Studio palette
pub const BG_BACKDROP: Color32 = Color32::from_rgb(0x0A, 0x0A, 0x0C);
pub const BG_SURFACE: Color32 = Color32::from_rgb(0x14, 0x14, 0x17);
pub const BG_STAGE: Color32 = Color32::from_rgb(0x0E, 0x0E, 0x11);
pub const CONTROL_FILL: Color32 = Color32::from_rgb(0x1C, 0x1C, 0x21);
pub const CONTROL_HOVER: Color32 = Color32::from_rgb(0x26, 0x26, 0x2D);
pub const CONTROL_ACTIVE: Color32 = Color32::from_rgb(0x2F, 0x2F, 0x38);
pub const BORDER_HAIRLINE: Color32 = Color32::from_rgb(0x26, 0x26, 0x2C);
pub const BORDER_ROW: Color32 = Color32::from_rgb(0x22, 0x22, 0x28);
pub const ACCENT_WHITE: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const INK_DARK: Color32 = Color32::from_rgb(0x0A, 0x0A, 0x0C);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xF4, 0xF4, 0xF5);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8B, 0x8B, 0x94);
pub const BADGE_BG: Color32 = Color32::from_rgb(0x1F, 0x1F, 0x26);
pub const BADGE_TEXT: Color32 = Color32::from_rgb(0xD4, 0xD4, 0xD8);

// Semantic status dots ONLY
pub const STATUS_ACTIVE: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const STATUS_PAUSED: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const STATUS_STANDBY: Color32 = Color32::from_rgb(0x71, 0x71, 0x7A);
pub const STATUS_DESTRUCTIVE: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);

#[must_use]
pub fn semibold_family() -> FontFamily {
    FontFamily::Name(Arc::from("semibold"))
}

#[must_use]
pub fn semibold_font(size: f32) -> FontId {
    FontId::new(size, semibold_family())
}

#[must_use]
pub fn mono_font(size: f32) -> FontId {
    FontId::monospace(size)
}

#[must_use]
pub const fn overlay_shadow() -> Shadow {
    Shadow {
        offset: [0, 8],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(125),
    }
}

pub fn apply_theme(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "plus_jakarta_regular".to_owned(),
        Arc::new(FontData::from_static(PLUS_JAKARTA_REGULAR)),
    );
    fonts.font_data.insert(
        "plus_jakarta_semibold".to_owned(),
        Arc::new(FontData::from_static(PLUS_JAKARTA_SEMIBOLD)),
    );
    fonts.font_data.insert(
        "jetbrains_mono".to_owned(),
        Arc::new(FontData::from_static(JETBRAINS_MONO_REGULAR)),
    );

    let mut proportional_chain = vec!["plus_jakarta_regular".to_owned()];
    if let Some(existing) = fonts.families.get(&FontFamily::Proportional) {
        for name in existing {
            if name != "plus_jakarta_regular" {
                proportional_chain.push(name.clone());
            }
        }
    }
    fonts
        .families
        .insert(FontFamily::Proportional, proportional_chain.clone());

    let mut semibold_chain = vec![
        "plus_jakarta_semibold".to_owned(),
        "plus_jakarta_regular".to_owned(),
    ];
    for name in &proportional_chain {
        if name != "plus_jakarta_regular" {
            semibold_chain.push(name.clone());
        }
    }
    fonts.families.insert(semibold_family(), semibold_chain);

    let mut mono_chain = vec!["jetbrains_mono".to_owned()];
    if let Some(existing) = fonts.families.get(&FontFamily::Monospace) {
        for name in existing {
            if name != "jetbrains_mono" {
                mono_chain.push(name.clone());
            }
        }
    }
    fonts.families.insert(FontFamily::Monospace, mono_chain);
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_BACKDROP;
    visuals.window_fill = BG_SURFACE;
    visuals.extreme_bg_color = BG_STAGE;
    visuals.faint_bg_color = BG_SURFACE;
    visuals.hyperlink_color = TEXT_PRIMARY;
    visuals.warn_fg_color = STATUS_PAUSED;
    visuals.error_fg_color = STATUS_DESTRUCTIVE;

    visuals.window_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.window_shadow = overlay_shadow();
    visuals.menu_corner_radius = CornerRadius::same(12);
    visuals.popup_shadow = overlay_shadow();

    visuals.widgets.noninteractive.bg_fill = BG_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(10);

    visuals.widgets.inactive.bg_fill = CONTROL_FILL;
    visuals.widgets.inactive.weak_bg_fill = CONTROL_FILL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(10);

    visuals.widgets.hovered.bg_fill = CONTROL_HOVER;
    visuals.widgets.hovered.weak_bg_fill = CONTROL_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x3A, 0x3A, 0x44));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5, ACCENT_WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(10);

    visuals.widgets.active.bg_fill = CONTROL_ACTIVE;
    visuals.widgets.active.weak_bg_fill = CONTROL_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x52, 0x52, 0x5E));
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, ACCENT_WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(10);

    visuals.widgets.open.bg_fill = CONTROL_HOVER;
    visuals.widgets.open.weak_bg_fill = CONTROL_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x3F, 0x3F, 0x4A));
    visuals.widgets.open.fg_stroke = Stroke::new(1.5, ACCENT_WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(10);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 42);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_WHITE);
    visuals.text_cursor.stroke = Stroke::new(1.5, ACCENT_WHITE);

    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.visuals = visuals;
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.spacing.window_margin = egui::Margin::same(18);
        style.spacing.menu_margin = egui::Margin::same(8);
        style
            .text_styles
            .insert(TextStyle::Heading, semibold_font(18.0));
        style
            .text_styles
            .insert(TextStyle::Body, FontId::proportional(13.5));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::proportional(13.0));
        style
            .text_styles
            .insert(TextStyle::Small, FontId::proportional(11.5));
        style
            .text_styles
            .insert(TextStyle::Monospace, mono_font(12.5));
    });
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(18.0)
}

#[must_use]
pub fn bg_overlay() -> Color32 {
    Color32::from_rgba_unmultiplied(18, 18, 22, 184)
}

#[must_use]
pub fn border_overlay() -> Color32 {
    Color32::from_rgba_unmultiplied(255, 255, 255, 24)
}

pub fn overlay_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(bg_overlay())
        .stroke(Stroke::new(1.0, border_overlay()))
        .corner_radius(CornerRadius::same(16))
        .shadow(overlay_shadow())
        .inner_margin(14.0)
}

#[must_use]
pub fn status_color(status: RuntimeStatus) -> Color32 {
    match status {
        RuntimeStatus::Active => STATUS_ACTIVE,
        RuntimeStatus::Standby | RuntimeStatus::Starting => STATUS_STANDBY,
        RuntimeStatus::Paused => STATUS_PAUSED,
        RuntimeStatus::ModelsMissing
        | RuntimeStatus::VisionError
        | RuntimeStatus::CameraError
        | RuntimeStatus::Stopped => STATUS_DESTRUCTIVE,
    }
}

#[must_use]
pub fn gesture_pill_label_and_color(state: GestureState, paused: bool) -> (&'static str, Color32) {
    if paused {
        return ("PAUSED", TEXT_MUTED);
    }
    match state {
        GestureState::NoHand => ("STANDBY", TEXT_MUTED),
        GestureState::Tracking => ("TRACKING", TEXT_PRIMARY),
        GestureState::FistClutch => ("FIST CLUTCH", TEXT_PRIMARY),
        GestureState::LeftPinchPending => ("LEFT PINCH", TEXT_PRIMARY),
        GestureState::LeftDragging => ("LEFT DRAG", TEXT_PRIMARY),
        GestureState::RightPinchPending => ("RIGHT CLICK", TEXT_PRIMARY),
        GestureState::MiddlePinchPending => ("MIDDLE CLICK", TEXT_PRIMARY),
        GestureState::ScrollActive => ("SCROLL", TEXT_PRIMARY),
        GestureState::ZoomActive => ("ZOOM", TEXT_PRIMARY),
        GestureState::PinkySwipeArmed => ("PINKY SWIPE", TEXT_PRIMARY),
        GestureState::IndexSwipeArmed => ("INDEX SWIPE", TEXT_PRIMARY),
    }
}

#[must_use]
pub fn preview_pill_label_and_color(telemetry: &TelemetrySnapshot) -> (&'static str, Color32) {
    if !telemetry.paused && telemetry.swipe_volume_active {
        match telemetry.gesture_state {
            GestureState::PinkySwipeArmed => return ("PINKY VOL", TEXT_PRIMARY),
            GestureState::IndexSwipeArmed => return ("INDEX VOL", TEXT_PRIMARY),
            _ => {}
        }
    }
    gesture_pill_label_and_color(telemetry.gesture_state, telemetry.paused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use airbornesis_core::Vec2;

    #[test]
    fn apply_theme_installs_monochrome_visuals_and_custom_fonts() {
        let ctx = egui::Context::default();
        apply_theme(&ctx);

        let families = ctx.fonts(|f| f.families());
        assert!(
            families.contains(&egui::FontFamily::Name("semibold".into())),
            "semibold font family must be registered"
        );

        let has_arrows = ctx.fonts_mut(|f| {
            f.has_glyphs(&egui::FontId::proportional(14.0), "↔→—")
                && f.has_glyphs(&egui::FontId::monospace(12.0), "0123.45 ms")
        });
        assert!(
            has_arrows,
            "fonts + fallback must support arrows and digits"
        );

        let style = ctx.style_of(egui::Theme::Dark);
        assert_eq!(
            style.visuals.panel_fill,
            Color32::from_rgb(0x0A, 0x0A, 0x0C)
        );
        assert_eq!(
            style.visuals.window_fill,
            Color32::from_rgb(0x14, 0x14, 0x17)
        );
        assert_ne!(
            style.visuals.widgets.hovered.bg_stroke.color,
            Color32::from_rgb(0x38, 0xBD, 0xF8)
        );
        assert!(
            bg_overlay().a() < 200,
            "status/HUD overlay alpha must be subtly translucent (<200)"
        );
    }

    #[test]
    fn status_and_gesture_pills_use_monochrome_and_semantic_dots_only() {
        assert_eq!(
            status_color(RuntimeStatus::Active),
            Color32::from_rgb(0x22, 0xC5, 0x5E)
        );
        assert_eq!(
            status_color(RuntimeStatus::Paused),
            Color32::from_rgb(0xF5, 0x9E, 0x0B)
        );
        assert_eq!(
            status_color(RuntimeStatus::Standby),
            Color32::from_rgb(0x71, 0x71, 0x7A)
        );
        assert_eq!(
            status_color(RuntimeStatus::VisionError),
            Color32::from_rgb(0xEF, 0x44, 0x44)
        );

        let mono_primary = Color32::from_rgb(0xF4, 0xF4, 0xF5);
        assert_eq!(
            gesture_pill_label_and_color(GestureState::PinkySwipeArmed, false),
            ("PINKY SWIPE", mono_primary)
        );
        assert_eq!(
            gesture_pill_label_and_color(GestureState::IndexSwipeArmed, false),
            ("INDEX SWIPE", mono_primary)
        );

        let vol_snap = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            gesture_state: GestureState::PinkySwipeArmed,
            swipe_origin: Some(Vec2::new(0.5, 0.5)),
            swipe_volume_active: true,
            ..TelemetrySnapshot::default()
        };
        assert_eq!(
            preview_pill_label_and_color(&vol_snap),
            ("PINKY VOL", mono_primary)
        );
    }
}

use crate::math::{Vec2, Vec3};

pub const WRIST: usize = 0;
pub const THUMB_CMC: usize = 1;
pub const THUMB_MCP: usize = 2;
pub const THUMB_IP: usize = 3;
pub const THUMB_TIP: usize = 4;
pub const INDEX_MCP: usize = 5;
pub const INDEX_PIP: usize = 6;
pub const INDEX_DIP: usize = 7;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_MCP: usize = 9;
pub const MIDDLE_PIP: usize = 10;
pub const MIDDLE_DIP: usize = 11;
pub const MIDDLE_TIP: usize = 12;
pub const RING_MCP: usize = 13;
pub const RING_PIP: usize = 14;
pub const RING_DIP: usize = 15;
pub const RING_TIP: usize = 16;
pub const PINKY_MCP: usize = 17;
pub const PINKY_PIP: usize = 18;
pub const PINKY_DIP: usize = 19;
pub const PINKY_TIP: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finger {
    Index = 0,
    Middle = 1,
    Ring = 2,
    Pinky = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FingerPosture {
    Extended,
    #[default]
    Neutral,
    Curled,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PinchRatios {
    pub index: f32,
    pub middle: f32,
    pub ring: f32,
}

/// 21 MediaPipe hand landmarks in normalized image coordinates `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandLandmarks {
    pub points: [Vec3; 21],
    /// Optional 3D metric hand world landmarks (in meters, centered near wrist/palm).
    pub world_points: Option<[Vec3; 21]>,
    pub confidence: f32,
    pub is_right_hand: bool,
}

impl Default for HandLandmarks {
    fn default() -> Self {
        Self {
            points: [Vec3::ZERO; 21],
            world_points: None,
            confidence: 0.0,
            is_right_hand: true,
        }
    }
}

impl HandLandmarks {
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.confidence.is_finite()
            && self.points.iter().all(|p| p.is_finite())
            && self
                .world_points
                .is_none_or(|wp| wp.iter().all(|p| p.is_finite()))
    }

    /// Rigid palm triangle centroid `(0.50*p5 + 0.35*p9 + 0.15*p0)` to eliminate pinch drift.
    #[must_use]
    pub fn palm_anchor(&self) -> Vec2 {
        let p5 = self.points[INDEX_MCP].xy();
        let p9 = self.points[MIDDLE_MCP].xy();
        let p0 = self.points[WRIST].xy();
        p5 * 0.50 + p9 * 0.35 + p0 * 0.15
    }

    /// Scale-invariant palm unit `max(||p9 - p0||_2, 1e-4)`.
    #[must_use]
    pub fn palm_scale(&self) -> f32 {
        self.points[MIDDLE_MCP]
            .xy()
            .distance(self.points[WRIST].xy())
            .max(1e-4)
    }

    /// Scale-normalized XY pinch ratios for Thumb-Index, Thumb-Middle, and Thumb-Ring.
    #[must_use]
    pub fn pinch_ratios(&self) -> PinchRatios {
        let s = self.palm_scale();
        let thumb = self.points[THUMB_TIP].xy();
        PinchRatios {
            index: thumb.distance(self.points[INDEX_TIP].xy()) / s,
            middle: thumb.distance(self.points[MIDDLE_TIP].xy()) / s,
            ring: thumb.distance(self.points[RING_TIP].xy()) / s,
        }
    }

    /// Full 3D Euclidean pinch ratios from metric `world_points`, when available.
    #[must_use]
    pub fn world_pinch_ratios(&self) -> Option<PinchRatios> {
        let wp = self.world_points?;
        let scale = wp[MIDDLE_MCP].distance(wp[WRIST]);
        if !scale.is_finite() || scale <= 1e-4 {
            return None;
        }
        let thumb = wp[THUMB_TIP];
        Some(PinchRatios {
            index: thumb.distance(wp[INDEX_TIP]) / scale,
            middle: thumb.distance(wp[MIDDLE_TIP]) / scale,
            ring: thumb.distance(wp[RING_TIP]) / scale,
        })
    }

    /// Assists foreshortened or slightly tilted Left-Click pinches using metric 3D `world_points`
    /// and lateral Thumb-to-Index DIP (`p7`) contact when Middle/Ring/Pinky stay upright.
    #[must_use]
    pub fn tilt_assisted_left_pinch_ratio(
        &self,
        ext_ratios: [f32; 4],
        middle_pinch_xy: f32,
        middle_enter_ratio: f32,
    ) -> f32 {
        self.tilt_assisted_left_pinch_ratio_for_state(
            ext_ratios,
            middle_pinch_xy,
            middle_enter_ratio,
            (middle_enter_ratio + 0.10).clamp(0.18, 0.75),
            false,
        )
    }

    /// State-aware Left-Click tilt assist applying drag/hold hysteresis up to `exit_ratio`
    /// while preserving strict entry cutoffs against flat-palm noise and Right-Click sweeps.
    #[must_use]
    pub fn tilt_assisted_left_pinch_ratio_for_state(
        &self,
        ext_ratios: [f32; 4],
        middle_pinch_xy: f32,
        enter_ratio: f32,
        exit_ratio: f32,
        in_left_hold: bool,
    ) -> f32 {
        let s = self.palm_scale();
        let xy_idx = self.pinch_ratios().index;
        let tip_to_pip = self.points[INDEX_TIP]
            .xy()
            .distance(self.points[INDEX_PIP].xy())
            / s;
        let mut best = xy_idx;

        let slack = if in_left_hold {
            (exit_ratio - enter_ratio).max(0.06)
        } else {
            0.0
        };
        let close_xy_limit = 0.35 + slack;
        let foreshortened_xy_limit = 0.42 + slack;
        let world_ext0_limit = if in_left_hold { 1.24 } else { 1.15 };
        let world_pinch_limit = if in_left_hold {
            (exit_ratio + 0.04).max(0.38)
        } else {
            0.34
        };

        let foreshortened_or_close = xy_idx < close_xy_limit
            || (xy_idx < foreshortened_xy_limit
                && tip_to_pip < 0.24
                && ext_ratios[0] < world_ext0_limit);
        if foreshortened_or_close
            && let Some(wp) = self.world_pinch_ratios()
            && wp.index < world_pinch_limit
            && wp.index + 0.06 < wp.middle
            && middle_pinch_xy >= (enter_ratio + 0.04).min(0.45)
        {
            best = best.min(wp.index);
        }

        let three_upright_ok = if in_left_hold {
            ext_ratios[1] > 1.12 && ext_ratios[1] >= ext_ratios[0] && ext_ratios[2] > 1.06
        } else {
            ext_ratios[1] > 1.16
                && ext_ratios[1] >= ext_ratios[0] + 0.04
                && ext_ratios[2] > 1.12
                && (ext_ratios[2] > 1.15 || ext_ratios[3] > 1.15)
        };
        let dip_xy_limit = 0.44 + slack;
        let dip_ext0_limit = if in_left_hold { 1.24 } else { 1.18 };
        if three_upright_ok && ext_ratios[0] < dip_ext0_limit && xy_idx < dip_xy_limit {
            let dip_ratio = self.points[THUMB_TIP]
                .xy()
                .distance(self.points[INDEX_DIP].xy())
                / s
                / 0.92;
            if middle_pinch_xy >= (enter_ratio + 0.07).min(0.45)
                && dip_ratio + 0.11 < middle_pinch_xy
            {
                best = best.min(dip_ratio);
            }
        }

        best
    }

    /// Tip-to-wrist over PIP-to-wrist ratios `[Index, Middle, Ring, Pinky]`.
    #[must_use]
    pub fn finger_extension_ratios(&self) -> [f32; 4] {
        let wrist = self.points[WRIST].xy();
        let pairs = [
            (INDEX_PIP, INDEX_TIP),
            (MIDDLE_PIP, MIDDLE_TIP),
            (RING_PIP, RING_TIP),
            (PINKY_PIP, PINKY_TIP),
        ];
        let mut out = [0.0; 4];
        for (idx, &(pip, tip)) in pairs.iter().enumerate() {
            let pip_dist = self.points[pip].xy().distance(wrist).max(1e-4);
            let tip_dist = self.points[tip].xy().distance(wrist);
            out[idx] = tip_dist / pip_dist;
        }
        out
    }

    #[must_use]
    pub fn thumb_extension_ratio(&self) -> f32 {
        let wrist = self.points[WRIST].xy();
        let ip_dist = self.points[THUMB_IP].xy().distance(wrist).max(1e-4);
        let tip_dist = self.points[THUMB_TIP].xy().distance(wrist);
        tip_dist / ip_dist
    }

    #[must_use]
    pub fn thumb_index_mcp_ratio(&self) -> f32 {
        let s = self.palm_scale();
        self.points[THUMB_TIP]
            .xy()
            .distance(self.points[INDEX_MCP].xy())
            / s
    }

    #[must_use]
    pub fn index_middle_spread(&self) -> f32 {
        let s = self.palm_scale();
        self.points[INDEX_TIP]
            .xy()
            .distance(self.points[MIDDLE_TIP].xy())
            / s
    }
}

/// Per-finger extension/curl hysteresis state tracker per `docs/GESTURES.md` 2.2.
#[derive(Debug, Clone, Copy, Default)]
pub struct FingerCurlTracker {
    postures: [FingerPosture; 4],
}

impl FingerCurlTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            postures: [FingerPosture::Neutral; 4],
        }
    }

    pub fn reset(&mut self) {
        self.postures = [FingerPosture::Neutral; 4];
    }

    pub fn update(&mut self, ratios: [f32; 4]) -> [FingerPosture; 4] {
        for (i, &ratio) in ratios.iter().enumerate() {
            let next = if ratio > 1.22 {
                FingerPosture::Extended
            } else if ratio < 0.98 {
                FingerPosture::Curled
            } else {
                match self.postures[i] {
                    FingerPosture::Extended if ratio >= 1.08 => FingerPosture::Extended,
                    FingerPosture::Curled if ratio <= 1.10 => FingerPosture::Curled,
                    _ => FingerPosture::Neutral,
                }
            };
            self.postures[i] = next;
        }
        self.postures
    }

    #[must_use]
    pub const fn postures(&self) -> [FingerPosture; 4] {
        self.postures
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_pinch_distance_detects_z_foreshortened_index_curl() {
        let mut lm = HandLandmarks {
            confidence: 0.95,
            ..Default::default()
        };
        lm.points[WRIST] = Vec3::new(0.50, 0.70, 0.0);
        // Slightly tilted palm foreshortens 2D wrist->middle_mcp length.
        lm.points[MIDDLE_MCP] = Vec3::new(0.50, 0.56, 0.0);
        lm.points[THUMB_TIP] = Vec3::new(0.45, 0.52, 0.0);
        lm.points[INDEX_TIP] = Vec3::new(0.495, 0.52, 0.0);
        lm.points[MIDDLE_TIP] = Vec3::new(0.52, 0.35, 0.0);
        lm.points[RING_TIP] = Vec3::new(0.56, 0.38, 0.0);

        // No world_points -> exact 2D XY ratio only.
        assert!(lm.world_pinch_ratios().is_none());
        let xy_only = lm.pinch_ratios();
        assert!(xy_only.index > 0.30);

        // With 3D metric world_points showing un-foreshortened 0.10m palm and 0.022m pinch:
        let mut wp = [Vec3::ZERO; 21];
        wp[WRIST] = Vec3::new(0.0, 0.05, 0.0);
        wp[MIDDLE_MCP] = Vec3::new(0.0, -0.05, 0.0); // 0.10 m scale
        wp[THUMB_TIP] = Vec3::new(-0.02, -0.03, -0.02);
        wp[INDEX_TIP] = Vec3::new(-0.002, -0.03, -0.032); // ~0.0216 m -> ~0.216 ratio
        wp[MIDDLE_TIP] = Vec3::new(0.01, -0.11, 0.0);
        wp[RING_TIP] = Vec3::new(0.03, -0.10, 0.0);
        lm.world_points = Some(wp);

        let world = lm.world_pinch_ratios().expect("world ratios present");
        assert!(world.index < 0.25, "expected < 0.25, got {}", world.index);
        assert!(world.middle > 0.60);
    }

    #[test]
    fn flat_upright_palm_ignores_noisy_monocular_z_and_right_click_dip_crossing() {
        // Case A: Flat open upright hand (uncompressed Index extending past PIP) with relaxed
        // thumb at xy=0.39 and spurious monocular world z under-predicting to 0.24.
        let mut flat = HandLandmarks {
            confidence: 0.96,
            ..Default::default()
        };
        flat.points[WRIST] = Vec3::new(0.50, 0.70, 0.0);
        flat.points[MIDDLE_MCP] = Vec3::new(0.50, 0.50, 0.0); // 0.20 full upright scale
        flat.points[INDEX_PIP] = Vec3::new(0.45, 0.43, 0.0);
        flat.points[INDEX_DIP] = Vec3::new(0.45, 0.36, 0.0);
        flat.points[INDEX_TIP] = Vec3::new(0.45, 0.31, 0.0); // extended well past PIP
        flat.points[MIDDLE_PIP] = Vec3::new(0.50, 0.40, 0.0);
        flat.points[MIDDLE_TIP] = Vec3::new(0.50, 0.30, 0.0);
        flat.points[RING_PIP] = Vec3::new(0.55, 0.42, 0.0);
        flat.points[RING_TIP] = Vec3::new(0.55, 0.33, 0.0);
        flat.points[PINKY_PIP] = Vec3::new(0.60, 0.46, 0.0);
        flat.points[PINKY_TIP] = Vec3::new(0.60, 0.38, 0.0);
        flat.points[THUMB_TIP] = Vec3::new(0.372, 0.31, 0.0); // xy distance = 0.078 -> ratio 0.39

        let mut wp = [Vec3::ZERO; 21];
        wp[WRIST] = Vec3::new(0.0, 0.05, 0.0);
        wp[MIDDLE_MCP] = Vec3::new(0.0, -0.05, 0.0);
        wp[THUMB_TIP] = Vec3::new(-0.02, -0.04, 0.0);
        wp[INDEX_TIP] = Vec3::new(-0.005, -0.04, -0.019); // noisy world ratio ~0.242 < 0.28
        wp[MIDDLE_TIP] = Vec3::new(0.01, -0.10, 0.0);
        flat.world_points = Some(wp);

        let ext = flat.finger_extension_ratios();
        let pinch = flat.pinch_ratios();
        let assisted = flat.tilt_assisted_left_pinch_ratio(ext, pinch.middle, 0.28);
        assert!(
            assisted >= 0.28,
            "flat upright open hand must resist noisy world z trigger (got assisted={assisted:.3})"
        );

        // Case B: Thumb sweeping past Index DIP on its way to Right-Click (middle_pinch_xy = 0.31).
        let mut right_prep = flat;
        right_prep.world_points = None;
        right_prep.points[INDEX_PIP] = Vec3::new(0.45, 0.43, 0.0);
        right_prep.points[INDEX_DIP] = Vec3::new(0.45, 0.41, 0.0);
        right_prep.points[INDEX_TIP] = Vec3::new(0.43, 0.39, 0.0); // relaxed/curled laterally (xy_idx = 0.316 >= 0.28)
        // Position thumb 0.040 (dip_ratio 0.217) from Index DIP and 0.062 (ratio 0.31) from Middle tip.
        right_prep.points[THUMB_TIP] = Vec3::new(0.49, 0.41, 0.0);
        right_prep.points[MIDDLE_TIP] = Vec3::new(0.49, 0.348, 0.0);
        let r_ext = right_prep.finger_extension_ratios();
        let r_pinch = right_prep.pinch_ratios();
        let r_assisted = right_prep.tilt_assisted_left_pinch_ratio(r_ext, r_pinch.middle, 0.28);
        assert!(
            r_assisted >= 0.28,
            "Right-Click thumb sweep past Index DIP must not trigger Left-Click assist (got {r_assisted:.3}, middle={:.3})",
            r_pinch.middle
        );

        // Case C: Relaxed laterally curved index finger (ext~1.01 < 1.15, tip_to_pip~0.255 >= 0.24, xy=0.43)
        // gliding during tracking with noisy monocular world z must not freeze cursor into LeftPinchPending.
        let mut relaxed_glide = flat;
        relaxed_glide.points[INDEX_PIP] = Vec3::new(0.45, 0.42, 0.0);
        relaxed_glide.points[INDEX_TIP] = Vec3::new(0.40, 0.43, 0.0);
        relaxed_glide.points[THUMB_TIP] = Vec3::new(0.314, 0.43, 0.0); // xy = 0.43
        let g_ext = relaxed_glide.finger_extension_ratios();
        let g_pinch = relaxed_glide.pinch_ratios();
        let g_assisted = relaxed_glide.tilt_assisted_left_pinch_ratio(g_ext, g_pinch.middle, 0.28);
        assert!(
            g_assisted >= 0.28,
            "relaxed-index glide without foreshortening must ignore noisy world z (got {g_assisted:.3})"
        );
    }

    #[test]
    fn tilt_assist_applies_exit_hysteresis_when_left_hold_active() {
        let mut lm = HandLandmarks {
            confidence: 0.96,
            ..Default::default()
        };
        lm.points[WRIST] = Vec3::new(0.50, 0.70, 0.0);
        lm.points[MIDDLE_MCP] = Vec3::new(0.50, 0.50, 0.0); // 0.20 scale
        lm.points[INDEX_PIP] = Vec3::new(0.45, 0.48, 0.0);
        lm.points[INDEX_DIP] = Vec3::new(0.45, 0.465, 0.0);
        lm.points[INDEX_TIP] = Vec3::new(0.45, 0.44, 0.0); // tip_to_pip = 0.20, ext ~ 1.18
        lm.points[MIDDLE_TIP] = Vec3::new(0.50, 0.30, 0.0);
        lm.points[RING_TIP] = Vec3::new(0.55, 0.33, 0.0);
        lm.points[PINKY_TIP] = Vec3::new(0.60, 0.38, 0.0);
        lm.points[THUMB_TIP] = Vec3::new(0.36, 0.44, 0.0); // xy_idx = 0.45

        let mut wp = [Vec3::ZERO; 21];
        wp[WRIST] = Vec3::new(0.0, 0.05, 0.0);
        wp[MIDDLE_MCP] = Vec3::new(0.0, -0.05, 0.0); // 0.10 m scale
        wp[THUMB_TIP] = Vec3::new(-0.02, -0.03, -0.01);
        wp[INDEX_TIP] = Vec3::new(0.0155, -0.03, -0.01); // wp.index = 0.355 (entry < 0.34 false, < exit 0.38 true)
        wp[MIDDLE_TIP] = Vec3::new(0.01, -0.11, 0.0);
        lm.world_points = Some(wp);

        let ext = lm.finger_extension_ratios();
        let pinch = lm.pinch_ratios();

        // Not holding yet -> strict entry thresholds apply (>= 0.28).
        let entry_ratio =
            lm.tilt_assisted_left_pinch_ratio_for_state(ext, pinch.middle, 0.28, 0.38, false);
        assert!(
            entry_ratio >= 0.38,
            "borderline drift pose must not enter fresh click (got {entry_ratio:.3})"
        );

        // Already holding LeftPinchPending/LeftDragging -> exit hysteresis preserves wp.index <= 0.38!
        let hold_ratio =
            lm.tilt_assisted_left_pinch_ratio_for_state(ext, pinch.middle, 0.28, 0.38, true);
        assert!(
            hold_ratio <= 0.38,
            "active hold must preserve 3D assist up to pinch_exit_ratio (got {hold_ratio:.3})"
        );

        // Genuine release past exit_ratio exits cleanly.
        wp[INDEX_TIP] = Vec3::new(0.022, -0.03, -0.01); // wp.index = 0.42 > 0.38
        lm.world_points = Some(wp);
        let rel_ratio =
            lm.tilt_assisted_left_pinch_ratio_for_state(ext, pinch.middle, 0.28, 0.38, true);
        assert!(
            rel_ratio > 0.38,
            "releasing past pinch_exit_ratio must release cleanly (got {rel_ratio:.3})"
        );
    }
}

use std::f32::consts::PI;

use crate::config::PointerConfig;
use crate::landmarks::HandLandmarks;
use crate::math::{Vec2, clamp_finite, smoothstep};

/// Trait for pointer stabilization filters so alternative filters can be swapped cleanly.
pub trait PointerFilter: Send {
    fn update(&mut self, sample: Vec2, dt: f32, confidence: f32) -> Vec2;
    fn reset(&mut self);
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneEuroParams {
    pub min_cutoff: f32,
    pub beta: f32,
    pub d_cutoff: f32,
    pub lead_tau_s: f32,
    pub lead_v0: f32,
    pub lead_v1: f32,
}

impl Default for OneEuroParams {
    fn default() -> Self {
        Self {
            min_cutoff: 1.2,
            beta: 0.04,
            d_cutoff: 1.0,
            lead_tau_s: 0.015,
            lead_v0: 0.20,
            lead_v1: 0.70,
        }
    }
}

impl OneEuroParams {
    /// Maps normalized user `smoothness` (`0.0` snappy .. `1.0` silky) onto
    /// log-interpolated `(min_cutoff, beta)` and `predictive_lead_ms` (`0..=25 ms`).
    #[must_use]
    pub fn from_pointer_config(cfg: &PointerConfig) -> Self {
        let s = clamp_finite(cfg.smoothness, 0.0, 1.0, 0.55);
        let min_cutoff = 3.0 * (0.6_f32 / 3.0_f32).powf(s);
        let beta = 0.12 * (0.01_f32 / 0.12_f32).powf(s);
        let lead_tau_s = (cfg.predictive_lead_ms.min(25) as f32) * 0.001;
        Self {
            min_cutoff,
            beta,
            d_cutoff: 1.0,
            lead_tau_s,
            lead_v0: 0.20,
            lead_v1: 0.70,
        }
    }
}

/// Coupled 2D One Euro Filter with optional speed-gated predictive lead compensation.
#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    params: OneEuroParams,
    initialized: bool,
    prev_raw: Vec2,
    prev_filtered: Vec2,
    prev_vel: Vec2,
    prev_output: Vec2,
}

impl Default for OneEuroFilter2D {
    fn default() -> Self {
        Self::new(OneEuroParams::default())
    }
}

impl OneEuroFilter2D {
    #[must_use]
    pub fn new(params: OneEuroParams) -> Self {
        Self {
            params,
            initialized: false,
            prev_raw: Vec2::ZERO,
            prev_filtered: Vec2::ZERO,
            prev_vel: Vec2::ZERO,
            prev_output: Vec2::ZERO,
        }
    }

    pub fn set_params(&mut self, params: OneEuroParams) {
        self.params = params;
    }

    #[must_use]
    pub const fn params(&self) -> &OneEuroParams {
        &self.params
    }

    #[must_use]
    pub const fn last_velocity(&self) -> Vec2 {
        self.prev_vel
    }

    #[inline]
    fn smoothing_alpha(dt: f32, cutoff_hz: f32) -> f32 {
        let fc = cutoff_hz.max(1e-4);
        let x = 2.0 * PI * fc * dt;
        x / (1.0 + x)
    }

    fn update_with_dwell(
        &mut self,
        sample: Vec2,
        dt: f32,
        dwell_floor_ratio: f32,
        dwell_v0: f32,
        dwell_v1: f32,
    ) -> Vec2 {
        if !sample.is_finite() {
            return if self.initialized {
                self.prev_output
            } else {
                Vec2::ZERO
            };
        }

        if !self.initialized {
            self.initialized = true;
            self.prev_raw = sample;
            self.prev_filtered = sample;
            self.prev_vel = Vec2::ZERO;
            self.prev_output = sample;
            return sample;
        }

        let dt = clamp_finite(dt, 1e-3, 0.25, 1.0 / 60.0);

        // Derivative of raw samples (Casiez 2012) avoids 1/alpha_x lag inflation
        // so `filtered_vel` accurately reflects normalized velocity in s^-1.
        let raw_vel = (sample - self.prev_raw) * (1.0 / dt);
        let alpha_d = Self::smoothing_alpha(dt, self.params.d_cutoff);
        let filtered_vel = raw_vel * alpha_d + self.prev_vel * (1.0 - alpha_d);

        let speed = filtered_vel.length();
        let floor_scale = if dwell_floor_ratio < 0.999 {
            let motion_gate = smoothstep(dwell_v0, dwell_v1, speed);
            dwell_floor_ratio + (1.0 - dwell_floor_ratio) * motion_gate
        } else {
            1.0
        };
        let cutoff = self.params.min_cutoff * floor_scale + self.params.beta * speed;
        let alpha_x = Self::smoothing_alpha(dt, cutoff);
        let filtered_pos = sample * alpha_x + self.prev_filtered * (1.0 - alpha_x);

        self.prev_raw = sample;
        self.prev_filtered = filtered_pos;
        self.prev_vel = filtered_vel;

        let out = if self.params.lead_tau_s > 0.0 {
            let gate = smoothstep(self.params.lead_v0, self.params.lead_v1, speed);
            filtered_pos + filtered_vel * (self.params.lead_tau_s * gate)
        } else {
            filtered_pos
        };

        self.prev_output = out;
        out
    }
}

impl PointerFilter for OneEuroFilter2D {
    fn update(&mut self, sample: Vec2, dt: f32, confidence: f32) -> Vec2 {
        // `confidence` is retained in the trait signature for future adaptive filters (e.g. Kalman).
        let _ = confidence;
        self.update_with_dwell(sample, dt, 1.0, 0.0, 1.0)
    }

    fn reset(&mut self) {
        self.initialized = false;
        self.prev_raw = Vec2::ZERO;
        self.prev_filtered = Vec2::ZERO;
        self.prev_vel = Vec2::ZERO;
        self.prev_output = Vec2::ZERO;
    }
}

/// Dual-regime adaptive `PointerFilter` that calms stationary hover tremor
/// below ~`0.065 s^-1` while restoring full `OneEuroFilter2D` responsiveness on sweeps.
#[derive(Debug, Clone)]
pub struct DwellPointerFilter {
    inner: OneEuroFilter2D,
}

impl DwellPointerFilter {
    const DWELL_FLOOR_RATIO: f32 = 0.50;
    const DWELL_V0: f32 = 0.012;
    const DWELL_V1: f32 = 0.045;

    #[must_use]
    pub fn new(params: OneEuroParams) -> Self {
        Self {
            inner: OneEuroFilter2D::new(params),
        }
    }

    pub fn set_params(&mut self, params: OneEuroParams) {
        self.inner.set_params(params);
    }

    #[must_use]
    pub const fn params(&self) -> &OneEuroParams {
        self.inner.params()
    }
}

impl Default for DwellPointerFilter {
    fn default() -> Self {
        Self::new(OneEuroParams::default())
    }
}

impl PointerFilter for DwellPointerFilter {
    fn update(&mut self, sample: Vec2, dt: f32, confidence: f32) -> Vec2 {
        let _ = confidence;
        self.inner.update_with_dwell(
            sample,
            dt,
            Self::DWELL_FLOOR_RATIO,
            Self::DWELL_V0,
            Self::DWELL_V1,
        )
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Lightweight 1D One Euro Filter for scalar signals (such as pinch-zoom spread).
#[derive(Debug, Clone, Copy)]
pub struct ScalarOneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    initialized: bool,
    prev_raw: f32,
    prev_filtered: f32,
    prev_vel: f32,
}

impl ScalarOneEuroFilter {
    #[must_use]
    pub const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            initialized: false,
            prev_raw: 0.0,
            prev_filtered: 0.0,
            prev_vel: 0.0,
        }
    }

    pub fn update(&mut self, sample: f32, dt: f32) -> f32 {
        if !sample.is_finite() {
            return if self.initialized {
                self.prev_filtered
            } else {
                0.0
            };
        }

        if !self.initialized {
            self.initialized = true;
            self.prev_raw = sample;
            self.prev_filtered = sample;
            self.prev_vel = 0.0;
            return sample;
        }

        let dt = clamp_finite(dt, 1e-3, 0.25, 1.0 / 60.0);
        let raw_vel = (sample - self.prev_raw) / dt;
        let alpha_d = OneEuroFilter2D::smoothing_alpha(dt, self.d_cutoff);
        let filtered_vel = raw_vel * alpha_d + self.prev_vel * (1.0 - alpha_d);

        let cutoff = self.min_cutoff + self.beta * filtered_vel.abs();
        let alpha_x = OneEuroFilter2D::smoothing_alpha(dt, cutoff);
        let filtered = sample * alpha_x + self.prev_filtered * (1.0 - alpha_x);

        self.prev_raw = sample;
        self.prev_filtered = filtered;
        self.prev_vel = filtered_vel;
        filtered
    }

    pub fn reset(&mut self) {
        self.initialized = false;
        self.prev_raw = 0.0;
        self.prev_filtered = 0.0;
        self.prev_vel = 0.0;
    }
}

/// Zero-allocation per-landmark temporal One Euro filter smoothing `[Vec3; 21]`
/// screen landmarks and optional metric 3D `world_points` without touching `palm_anchor`
/// latency inside `PointerFilter`.
#[derive(Debug, Clone)]
pub struct LandmarkOneEuroFilter {
    filters: [ScalarOneEuroFilter; 63],
    world_filters: [ScalarOneEuroFilter; 63],
    world_active: bool,
}

impl Default for LandmarkOneEuroFilter {
    fn default() -> Self {
        Self::new(6.0, 2.2, 2.0)
    }
}

impl LandmarkOneEuroFilter {
    #[must_use]
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        let base = ScalarOneEuroFilter::new(min_cutoff, beta, d_cutoff);
        Self {
            filters: [base; 63],
            world_filters: [base; 63],
            world_active: false,
        }
    }

    pub fn update(&mut self, lm: &HandLandmarks, dt: f32) -> HandLandmarks {
        let mut points = lm.points;
        for (i, pt) in points.iter_mut().enumerate() {
            let base = i * 3;
            pt.x = self.filters[base].update(pt.x, dt);
            pt.y = self.filters[base + 1].update(pt.y, dt);
            pt.z = self.filters[base + 2].update(pt.z, dt);
        }

        let world_points = match lm.world_points {
            Some(mut wp) => {
                self.world_active = true;
                for (i, pt) in wp.iter_mut().enumerate() {
                    let base = i * 3;
                    pt.x = self.world_filters[base].update(pt.x, dt);
                    pt.y = self.world_filters[base + 1].update(pt.y, dt);
                    pt.z = self.world_filters[base + 2].update(pt.z, dt);
                }
                Some(wp)
            }
            None => {
                if self.world_active {
                    for f in &mut self.world_filters {
                        f.reset();
                    }
                    self.world_active = false;
                }
                None
            }
        };

        HandLandmarks {
            points,
            world_points,
            confidence: lm.confidence,
            is_right_hand: lm.is_right_hand,
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        if self.world_active {
            for f in &mut self.world_filters {
                f.reset();
            }
            self.world_active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_euro_dampens_high_frequency_jitter_on_sine_wave() {
        let params = OneEuroParams {
            lead_tau_s: 0.0,
            ..OneEuroParams::default()
        };
        let mut noisy_filter = OneEuroFilter2D::new(params);
        let mut clean_filter = OneEuroFilter2D::new(params);
        let dt = 1.0 / 60.0;
        let mut raw_jitter_energy = 0.0f32;
        let mut filtered_jitter_energy = 0.0f32;

        for i in 0..240 {
            let t = i as f32 * dt;
            // Slow intentional 0.5 Hz motion + 20 Hz jitter
            let base = Vec2::new(
                0.5 + 0.1 * (2.0 * std::f32::consts::PI * 0.5 * t).sin(),
                0.5,
            );
            let noise = Vec2::new(
                0.008 * (2.0 * std::f32::consts::PI * 20.0 * t).sin(),
                0.008 * (2.0 * std::f32::consts::PI * 23.0 * t).cos(),
            );
            let noisy = base + noise;
            let out_noisy = noisy_filter.update(noisy, dt, 1.0);
            let out_clean = clean_filter.update(base, dt, 1.0);

            if i >= 60 {
                raw_jitter_energy += (noisy - base).length_sq();
                filtered_jitter_energy += (out_noisy - out_clean).length_sq();
            }
        }

        assert!(
            filtered_jitter_energy < raw_jitter_energy * 0.15,
            "expected >=85% noise energy reduction: raw={raw_jitter_energy}, filtered={filtered_jitter_energy}"
        );
    }

    #[test]
    fn speed_gated_lead_is_zero_when_slow_and_active_when_fast() {
        let params_no_lead = OneEuroParams {
            lead_tau_s: 0.0,
            ..OneEuroParams::default()
        };
        let params_with_lead = OneEuroParams {
            lead_tau_s: 0.020,
            ..OneEuroParams::default()
        };

        // Slow motion (~0.05 s^-1 < v0 = 0.20): output must match no-lead filter.
        let mut slow_a = OneEuroFilter2D::new(params_no_lead);
        let mut slow_b = OneEuroFilter2D::new(params_with_lead);
        let dt = 1.0 / 60.0;
        for i in 0..30 {
            let p = Vec2::new(0.2 + i as f32 * 0.05 * dt, 0.5);
            let a = slow_a.update(p, dt, 1.0);
            let b = slow_b.update(p, dt, 1.0);
            assert!((a - b).length() < 1e-6);
        }

        // Fast sweep (~1.2 s^-1 > v1 = 0.70): lead filter advances ahead along velocity.
        let mut fast_a = OneEuroFilter2D::new(params_no_lead);
        let mut fast_b = OneEuroFilter2D::new(params_with_lead);
        let mut last_a = Vec2::ZERO;
        let mut last_b = Vec2::ZERO;
        for i in 0..30 {
            let p = Vec2::new(0.1 + i as f32 * 1.2 * dt, 0.5);
            last_a = fast_a.update(p, dt, 1.0);
            last_b = fast_b.update(p, dt, 1.0);
        }
        assert!(last_b.x > last_a.x + 0.01);
    }

    #[test]
    fn ignores_non_finite_samples_without_poisoning_state() {
        let mut filter = OneEuroFilter2D::default();
        let ok = filter.update(Vec2::new(0.4, 0.6), 0.016, 1.0);
        let nan_out = filter.update(Vec2::new(f32::NAN, 0.6), 0.016, 1.0);
        assert!(nan_out.is_finite());
        assert!((nan_out - ok).length() < 1e-6);
    }

    #[test]
    fn smoothness_mapping_covers_spec_ranges() {
        let snappy_cfg = PointerConfig {
            smoothness: 0.0,
            ..PointerConfig::default()
        };
        let snappy = OneEuroParams::from_pointer_config(&snappy_cfg);
        assert!((snappy.min_cutoff - 3.0).abs() < 1e-5);
        assert!((snappy.beta - 0.12).abs() < 1e-5);

        let smooth_cfg = PointerConfig {
            smoothness: 1.0,
            ..PointerConfig::default()
        };
        let smooth = OneEuroParams::from_pointer_config(&smooth_cfg);
        assert!((smooth.min_cutoff - 0.6).abs() < 1e-5);
        assert!((smooth.beta - 0.01).abs() < 1e-5);
    }

    #[test]
    fn scalar_one_euro_dampens_oscillation_without_state_poisoning() {
        let mut f = ScalarOneEuroFilter::new(2.0, 0.05, 1.0);
        let mut max_dev = 0.0_f32;
        for i in 0..30 {
            let sample = if i % 2 == 0 { 0.50 } else { 0.54 };
            let out = f.update(sample, 1.0 / 60.0);
            if i > 10 {
                max_dev = max_dev.max((out - 0.52).abs());
            }
        }
        assert!(
            max_dev < 0.01,
            "expected scalar filter to dampen +-0.02 alternation, max_dev={max_dev}"
        );
        assert!(f.update(f32::NAN, 1.0 / 60.0).is_finite());
    }

    #[test]
    fn landmark_one_euro_dampens_tip_jitter_while_preserving_palm_dimensions() {
        use crate::landmarks::{HandLandmarks, INDEX_TIP, MIDDLE_MCP, WRIST};
        use crate::math::Vec3;

        let mut filter = LandmarkOneEuroFilter::new(5.0, 0.08, 1.5);
        let mut max_dev = 0.0_f32;
        for i in 0..30 {
            let mut lm = HandLandmarks {
                confidence: 0.95,
                ..Default::default()
            };
            lm.points[WRIST] = Vec3::new(0.50, 0.70, 0.0);
            lm.points[MIDDLE_MCP] = Vec3::new(0.50, 0.50, 0.0);
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            lm.points[INDEX_TIP] = Vec3::new(0.45 + 0.015 * sign, 0.30, 0.0);

            let out = filter.update(&lm, 1.0 / 60.0);
            if i > 10 {
                max_dev = max_dev.max((out.points[INDEX_TIP].x - 0.45).abs());
            }
            assert!((out.points[WRIST].x - 0.50).abs() < 1e-5);
        }
        assert!(
            max_dev < 0.006,
            "expected landmark smoother to attenuate +-0.015 tip chatter (got max_dev={max_dev})"
        );
        filter.reset();
    }

    #[test]
    fn dwell_filter_calms_slow_hover_without_lagging_fast_sweeps() {
        let params = OneEuroParams::from_pointer_config(&PointerConfig::default());
        let mut vanilla = OneEuroFilter2D::new(params);
        let mut dwell = DwellPointerFilter::new(params);
        let dt = 1.0 / 60.0;

        // Stationary hover with realistic low-frequency wrist/camera tremor (~4 Hz, 0.0014 amp).
        let center = Vec2::new(0.50, 0.50);
        let mut vanilla_energy = 0.0_f32;
        let mut dwell_energy = 0.0_f32;
        for i in 0..180 {
            let t = i as f32 * dt;
            let noise = Vec2::new(
                0.0014 * (2.0 * std::f32::consts::PI * 4.0 * t).sin(),
                0.0014 * (2.0 * std::f32::consts::PI * 4.7 * t).sin(),
            );
            let sample = center + noise;
            let v_out = vanilla.update(sample, dt, 1.0);
            let d_out = dwell.update(sample, dt, 1.0);
            if i >= 60 {
                vanilla_energy += (v_out - center).length_sq();
                dwell_energy += (d_out - center).length_sq();
            }
        }
        assert!(
            dwell_energy < vanilla_energy * 0.40,
            "dwell filter must materially attenuate hover tremor (dwell={dwell_energy:.6}, vanilla={vanilla_energy:.6})"
        );

        // Fast sweep (~0.9 s^-1): DwellPointerFilter must catch up closely to vanilla OneEuro.
        vanilla.reset();
        dwell.reset();
        let mut last_v = Vec2::ZERO;
        let mut last_d = Vec2::ZERO;
        for i in 0..25 {
            let p = Vec2::new(0.20 + i as f32 * 0.9 * dt, 0.50);
            last_v = vanilla.update(p, dt, 1.0);
            last_d = dwell.update(p, dt, 1.0);
        }
        assert!(
            (last_v - last_d).length() < 0.002,
            "fast sweep response should match vanilla OneEuro (diff={:.5})",
            (last_v - last_d).length()
        );
    }

    #[test]
    fn dwell_filter_does_not_suppress_deliberate_slow_aiming() {
        let params = OneEuroParams::from_pointer_config(&PointerConfig::default());
        let mut vanilla = OneEuroFilter2D::new(params);
        let mut dwell = DwellPointerFilter::new(params);
        let dt = 1.0 / 60.0;

        // Deliberate slow aiming sweep (0.06 s^-1) must NOT stay trapped in dwell attenuation.
        let mut last_v = Vec2::ZERO;
        let mut last_d = Vec2::ZERO;
        for i in 0..30 {
            let p = Vec2::new(0.30 + i as f32 * 0.06 * dt, 0.50);
            last_v = vanilla.update(p, dt, 1.0);
            last_d = dwell.update(p, dt, 1.0);
        }
        assert!(
            (last_v - last_d).length() < 0.001,
            "0.06 s^-1 deliberate aiming should match vanilla OneEuro closely (diff={:.5})",
            (last_v - last_d).length()
        );
    }

    #[test]
    fn landmark_one_euro_responds_rapidly_to_fast_pinch_snap() {
        use crate::landmarks::{HandLandmarks, INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST};
        use crate::math::Vec3;

        let mut filter = LandmarkOneEuroFilter::default();
        let dt = 1.0 / 60.0;
        let build = |tip_x: f32| -> HandLandmarks {
            let mut lm = HandLandmarks {
                confidence: 0.98,
                ..Default::default()
            };
            lm.points[WRIST] = Vec3::new(0.50, 0.70, 0.0);
            lm.points[MIDDLE_MCP] = Vec3::new(0.50, 0.50, 0.0);
            lm.points[THUMB_TIP] = Vec3::new(0.42, 0.45, 0.0);
            lm.points[INDEX_TIP] = Vec3::new(tip_x, 0.45, 0.0);
            lm
        };

        for _ in 0..10 {
            let _ = filter.update(&build(0.52), dt);
        }
        // Quick monotonic closure toward thumb over 3 frames (50 ms).
        let mut out = HandLandmarks::default();
        for x in [0.49, 0.46, 0.435] {
            out = filter.update(&build(x), dt);
        }
        let ratio = out.pinch_ratios().index;
        assert!(
            ratio < 0.25,
            "fast pinch closure should reach pinch threshold within 3 frames (got ratio={ratio:.3})"
        );
    }
}

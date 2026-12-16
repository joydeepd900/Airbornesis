use std::f32::consts::PI;

use crate::config::PointerConfig;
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
}

impl PointerFilter for OneEuroFilter2D {
    fn update(&mut self, sample: Vec2, dt: f32, confidence: f32) -> Vec2 {
        // `confidence` is retained in the trait signature for future adaptive filters (e.g. Kalman).
        let _ = confidence;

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
        let cutoff = self.params.min_cutoff + self.params.beta * speed;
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

    fn reset(&mut self) {
        self.initialized = false;
        self.prev_raw = Vec2::ZERO;
        self.prev_filtered = Vec2::ZERO;
        self.prev_vel = Vec2::ZERO;
        self.prev_output = Vec2::ZERO;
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
}

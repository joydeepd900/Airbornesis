use crate::config::PointerConfig;
use crate::math::{Vec2, clamp_finite};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchpadBallisticsParams {
    pub sensitivity: f32,
    pub acceleration: f32,
    pub deadzone: f32,
    pub g_min: f32,
    pub g_max: f32,
    pub k_slope: f32,
    pub v_mid: f32,
    pub d_ref: f32,
}

impl Default for TouchpadBallisticsParams {
    fn default() -> Self {
        Self {
            sensitivity: 1.0,
            acceleration: 1.0,
            deadzone: 0.0006,
            g_min: 0.72,
            g_max: 2.80,
            k_slope: 6.0,
            v_mid: 0.38,
            d_ref: 1920.0,
        }
    }
}

impl TouchpadBallisticsParams {
    #[must_use]
    pub fn from_pointer_config(cfg: &PointerConfig) -> Self {
        Self {
            sensitivity: cfg.sensitivity,
            acceleration: cfg.acceleration,
            deadzone: cfg.deadzone,
            ..Self::default()
        }
    }
}

/// Relative touchpad-parity ballistics with soft-knee deadzone, sigmoid gain,
/// and exact sub-pixel remainder accumulation.
#[derive(Debug, Clone)]
pub struct TouchpadBallistics {
    params: TouchpadBallisticsParams,
    prev_pos: Option<Vec2>,
    remainder: Vec2,
    deadzone_elapsed_s: f32,
}

impl Default for TouchpadBallistics {
    fn default() -> Self {
        Self::new(TouchpadBallisticsParams::default())
    }
}

impl TouchpadBallistics {
    #[must_use]
    pub fn new(params: TouchpadBallisticsParams) -> Self {
        Self {
            params,
            prev_pos: None,
            remainder: Vec2::ZERO,
            deadzone_elapsed_s: 0.0,
        }
    }

    pub fn set_params(&mut self, params: TouchpadBallisticsParams) {
        self.params = params;
    }

    #[must_use]
    pub const fn params(&self) -> &TouchpadBallisticsParams {
        &self.params
    }

    #[must_use]
    pub const fn remainder(&self) -> Vec2 {
        self.remainder
    }

    pub fn reset(&mut self) {
        self.prev_pos = None;
        self.remainder = Vec2::ZERO;
        self.deadzone_elapsed_s = 0.0;
    }

    pub fn accumulate_pixels(&mut self, delta_px: Vec2) -> (i32, i32) {
        if !delta_px.is_finite() {
            return (0, 0);
        }
        self.remainder += delta_px;
        let emit_x = self.remainder.x.trunc().clamp(-100_000.0, 100_000.0) as i32;
        let emit_y = self.remainder.y.trunc().clamp(-100_000.0, 100_000.0) as i32;
        self.remainder.x -= emit_x as f32;
        self.remainder.y -= emit_y as f32;
        (emit_x, emit_y)
    }

    pub fn update(&mut self, pos: Vec2, dt: f32) -> (i32, i32) {
        if !pos.is_finite() {
            return (0, 0);
        }
        let Some(prev) = self.prev_pos else {
            self.prev_pos = Some(pos);
            self.deadzone_elapsed_s = 0.0;
            return (0, 0);
        };

        let dt = clamp_finite(dt, 1e-3, 0.25, 1.0 / 60.0);
        let dp = pos - prev;
        let d = dp.length();

        if d <= self.params.deadzone || d <= 1e-9 {
            self.deadzone_elapsed_s = (self.deadzone_elapsed_s + dt).min(0.25);
            return (0, 0);
        }

        let dp_prime = dp * ((d - self.params.deadzone) / d);
        self.prev_pos = Some(prev + dp_prime);
        let effective_dt = clamp_finite(self.deadzone_elapsed_s + dt, 1e-3, 0.25, dt);
        self.deadzone_elapsed_s = 0.0;
        let velocity = dp_prime.length() / effective_dt;
        let exponent = (-self.params.k_slope * (velocity - self.params.v_mid)).clamp(-60.0, 60.0);
        let sigmoid = 1.0 / (1.0 + exponent.exp());
        let g_curve = self.params.g_min + (self.params.g_max - self.params.g_min) * sigmoid;
        let accel = clamp_finite(self.params.acceleration, 0.0, 1.0, 1.0);
        let gain = 1.0 + accel * (g_curve - 1.0);

        let delta_px = dp_prime * (self.params.sensitivity * gain * self.params.d_ref);
        self.accumulate_pixels(delta_px)
    }
}

/// Maps normalized palm coordinates inside a calibrated comfort box into `[0.0, 1.0]^2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveZoneMapper {
    x_min: f32,
    y_min: f32,
    x_max: f32,
    y_max: f32,
}

impl Default for ActiveZoneMapper {
    fn default() -> Self {
        Self::new([0.15, 0.15, 0.85, 0.85])
    }
}

impl ActiveZoneMapper {
    #[must_use]
    pub fn new(zone: [f32; 4]) -> Self {
        let mut x_min = clamp_finite(zone[0], 0.0, 1.0, 0.15);
        let mut y_min = clamp_finite(zone[1], 0.0, 1.0, 0.15);
        let mut x_max = clamp_finite(zone[2], 0.0, 1.0, 0.85);
        let mut y_max = clamp_finite(zone[3], 0.0, 1.0, 0.85);
        if x_max - x_min < 0.05 {
            x_min = 0.15;
            x_max = 0.85;
        }
        if y_max - y_min < 0.05 {
            y_min = 0.15;
            y_max = 0.85;
        }
        Self {
            x_min,
            y_min,
            x_max,
            y_max,
        }
    }

    pub fn set_zone(&mut self, zone: [f32; 4]) {
        *self = Self::new(zone);
    }

    #[must_use]
    pub const fn zone(&self) -> [f32; 4] {
        [self.x_min, self.y_min, self.x_max, self.y_max]
    }

    #[must_use]
    pub fn map(&self, pos: Vec2) -> Vec2 {
        if !pos.is_finite() {
            return Vec2::new(0.5, 0.5);
        }
        let u = ((pos.x - self.x_min) / (self.x_max - self.x_min)).clamp(0.0, 1.0);
        let v = ((pos.y - self.y_min) / (self.y_max - self.y_min)).clamp(0.0, 1.0);
        Vec2::new(u, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpixel_accumulator_100_quarter_pixel_moves_emit_exact_25_px() {
        let mut b = TouchpadBallistics::default();
        let mut total_x = 0i32;
        let mut total_y = 0i32;
        for _ in 0..100 {
            let (dx, dy) = b.accumulate_pixels(Vec2::new(0.25, -0.25));
            total_x += dx;
            total_y += dy;
        }
        assert_eq!(total_x, 25);
        assert_eq!(total_y, -25);
        assert!(b.remainder().length() < 1e-6);
    }

    #[test]
    fn deadzone_zeros_micro_jitter_and_passes_larger_moves() {
        let mut b = TouchpadBallistics::default();
        assert_eq!(b.update(Vec2::new(0.5, 0.5), 0.016), (0, 0));
        // Oscillating +/-0.0004 tremor < default deadzone 0.0006 -> zeroed forever
        for i in 0..10 {
            let off = if i % 2 == 0 { 0.0004 } else { -0.0004 };
            assert_eq!(b.update(Vec2::new(0.5 + off, 0.5), 0.016), (0, 0));
        }
        // Displacement of 0.01 > deadzone -> emits positive dx
        let (dx, dy) = b.update(Vec2::new(0.5108, 0.5), 0.016);
        assert!(dx > 0);
        assert_eq!(dy, 0);
    }

    #[test]
    fn follower_deadzone_accumulates_slow_steady_motion_without_velocity_spike() {
        let mut b = TouchpadBallistics::default();
        let dt = 1.0 / 60.0;
        b.update(Vec2::new(0.20, 0.50), dt);

        // Steady slow glide of 0.0003/frame (< 0.0006 deadzone per frame) over 20 frames (0.006 total).
        let mut steps = Vec::new();
        for i in 1..=20 {
            let (dx, dy) = b.update(Vec2::new(0.20 + i as f32 * 0.0003, 0.50), dt);
            assert_eq!(dy, 0);
            steps.push(dx);
        }
        let total_dx: i32 = steps.iter().sum();
        assert!(
            total_dx >= 6,
            "slow steady motion below per-frame deadzone must accumulate pixels, got steps={steps:?}"
        );
        // No artificial multi-frame exit velocity spike (step should stay near 0..2 px).
        let max_step = steps.iter().copied().max().unwrap_or(0);
        assert!(
            max_step <= 2,
            "deadzone exit must use accumulated elapsed dt without velocity spike (steps={steps:?})"
        );
    }

    #[test]
    fn sigmoid_acceleration_gives_higher_gain_for_fast_sweeps() {
        let mut slow = TouchpadBallistics::new(TouchpadBallisticsParams {
            deadzone: 0.0,
            ..TouchpadBallisticsParams::default()
        });
        let mut fast = TouchpadBallistics::new(TouchpadBallisticsParams {
            deadzone: 0.0,
            ..TouchpadBallisticsParams::default()
        });

        let dt = 1.0 / 60.0;
        let mut slow_total = 0;
        slow.update(Vec2::new(0.2, 0.5), dt);
        for i in 1..=20 {
            // 0.002 per step -> v = 0.12 s^-1 (low gain ~0.7x)
            let (dx, _) = slow.update(Vec2::new(0.2 + i as f32 * 0.002, 0.5), dt);
            slow_total += dx;
        }

        fast.update(Vec2::new(0.2, 0.5), dt);
        // Same total normalized travel (0.04) in 2 steps -> v = 1.2 s^-1 (high gain ~2.7x)
        let (dx1, _) = fast.update(Vec2::new(0.22, 0.5), dt);
        let (dx2, _) = fast.update(Vec2::new(0.24, 0.5), dt);
        let fast_total = dx1 + dx2;

        assert!(
            fast_total > slow_total * 2,
            "expected fast_total ({fast_total}) > 2 * slow_total ({slow_total})"
        );
    }

    #[test]
    fn active_zone_mapper_clamps_and_rescales() {
        let mapper = ActiveZoneMapper::new([0.2, 0.2, 0.8, 0.8]);
        assert!((mapper.map(Vec2::new(0.2, 0.2)) - Vec2::ZERO).length() < 1e-6);
        assert!((mapper.map(Vec2::new(0.8, 0.8)) - Vec2::new(1.0, 1.0)).length() < 1e-6);
        assert!((mapper.map(Vec2::new(0.5, 0.5)) - Vec2::new(0.5, 0.5)).length() < 1e-6);
        assert!((mapper.map(Vec2::new(0.0, 1.5)) - Vec2::new(0.0, 1.0)).length() < 1e-6);
    }
}

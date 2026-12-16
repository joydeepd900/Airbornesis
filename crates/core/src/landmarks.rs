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
    pub confidence: f32,
    pub is_right_hand: bool,
}

impl Default for HandLandmarks {
    fn default() -> Self {
        Self {
            points: [Vec3::ZERO; 21],
            confidence: 0.0,
            is_right_hand: true,
        }
    }
}

impl HandLandmarks {
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.confidence.is_finite() && self.points.iter().all(|p| p.is_finite())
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

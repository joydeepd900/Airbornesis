use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{ConfigError, LandmarkBackend, write_atomic_toml};
use crate::landmarks::{
    HandLandmarks, INDEX_DIP, INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_DIP, MIDDLE_MCP, MIDDLE_PIP,
    MIDDLE_TIP, PINKY_DIP, PINKY_MCP, PINKY_PIP, RING_DIP, RING_MCP, RING_PIP, RING_TIP, THUMB_IP,
    THUMB_MCP, THUMB_TIP, WRIST,
};
use crate::math::{Vec2, clamp_finite};

pub const PERSONAL_FEATURE_DIM: usize = 32;
pub const PERSONAL_HIDDEN_DIM: usize = 16;
pub const PERSONAL_CLASS_COUNT: usize = 3;
pub const MIN_CALIBRATION_SAMPLES_PER_CLASS: usize = 12;
pub const MIN_CALIBRATION_TRAIN_ACCURACY: f32 = 0.85;
pub const MIN_CALIBRATION_CLASS_RECALL: f32 = 0.75;
pub const MIN_CALIBRATION_CENTROID_GAP: f32 = 0.15;
const MAX_SAMPLES_PER_CLASS_FIT: usize = 40;
const FIT_EPOCHS: usize = 90;

#[derive(Debug, Error)]
pub enum CalibrationFitError {
    #[error(
        "need at least {MIN_CALIBRATION_SAMPLES_PER_CLASS} valid frames per pose \
         (got open={open}, left={left}, right={right})"
    )]
    InsufficientSamples {
        open: usize,
        left: usize,
        right: usize,
    },
    #[error(
        "poses were too similar to separate cleanly ({accuracy_pct}% fit, {min_class_pct}% weakest pose); \
         hold Open, Left-Click, and Right-Click distinctly and retry"
    )]
    LowSeparation {
        accuracy_pct: u32,
        min_class_pct: u32,
    },
    #[error("failed to save personal click profile: {0}")]
    Io(#[from] ConfigError),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationFitSummary {
    pub elapsed_ms: f32,
    pub train_accuracy: f32,
    pub sample_counts: [usize; PERSONAL_CLASS_COUNT],
}

/// Compact pure-Rust `[32 -> 16 -> 3]` pose classifier distinguishing Open Hover,
/// Personal Left-Click (including slight hand tilt), and Right-Click poses
/// (`579` total trainable parameters, allocation-free per-frame inference).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalClickProfile {
    pub version: u32,
    #[serde(default)]
    pub model_backend: LandmarkBackend,
    pub train_accuracy: f32,
    pub sample_counts: [usize; PERSONAL_CLASS_COUNT],
    pub feature_mean: [f32; PERSONAL_FEATURE_DIM],
    pub feature_inv_std: [f32; PERSONAL_FEATURE_DIM],
    pub w1: [[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
    pub b1: [f32; PERSONAL_HIDDEN_DIM],
    pub w2: [[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
    pub b2: [f32; PERSONAL_CLASS_COUNT],
}

impl PersonalClickProfile {
    /// Returns `[p_open, p_left_click, p_right_click]` softmax probabilities for `lm`.
    #[must_use]
    pub fn predict_probs(&self, lm: &HandLandmarks) -> [f32; PERSONAL_CLASS_COUNT] {
        let feat = extract_click_features(lm);
        let mut x = [0.0_f32; PERSONAL_FEATURE_DIM];
        for (j, out_x) in x.iter_mut().enumerate() {
            let norm = (feat[j] - self.feature_mean[j]) * self.feature_inv_std[j];
            *out_x = clamp_finite(norm, -6.0, 6.0, 0.0);
        }
        let (_, _, probs) = mlp_forward(&x, &self.w1, &self.b1, &self.w2, &self.b2);
        probs
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.version == 1
            && self.train_accuracy.is_finite()
            && self.feature_mean.iter().all(|v| v.is_finite())
            && self
                .feature_inv_std
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
            && self.b1.iter().all(|v| v.is_finite())
            && self.b2.iter().all(|v| v.is_finite())
            && self.w1.iter().flatten().all(|v| v.is_finite())
            && self.w2.iter().flatten().all(|v| v.is_finite())
    }

    pub fn from_toml_str(input: &str) -> Result<Self, ConfigError> {
        let profile: Self = toml::from_str(input)?;
        if profile.version != 1 {
            return Err(ConfigError::UnsupportedVersion(profile.version));
        }
        if !profile.is_valid() {
            return Err(ConfigError::UnsupportedVersion(profile.version));
        }
        Ok(profile)
    }

    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn load_optional(path: &Path) -> Result<Option<Self>, ConfigError> {
        match fs::read_to_string(path) {
            Ok(raw) => Self::from_toml_str(&raw).map(Some),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(ConfigError::Io {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), ConfigError> {
        let serialized = self.to_toml_string()?;
        write_atomic_toml(path, &serialized, "personal_click.toml")
    }
}

/// Extracts 32 scale-, rotation-, and handedness-canonicalized pose features (`[-4, 4]`).
#[must_use]
pub fn extract_click_features(lm: &HandLandmarks) -> [f32; PERSONAL_FEATURE_DIM] {
    let mut out = [0.0_f32; PERSONAL_FEATURE_DIM];
    if !lm.is_finite() {
        return out;
    }

    let s = lm.palm_scale();
    let inv_s = 1.0 / s;
    let pinch = lm.pinch_ratios();
    let ext = lm.finger_extension_ratios();

    let p0 = lm.points[WRIST].xy();
    let p4 = lm.points[THUMB_TIP].xy();
    let p5 = lm.points[INDEX_MCP].xy();
    let p6 = lm.points[INDEX_PIP].xy();
    let p7 = lm.points[INDEX_DIP].xy();
    let p8 = lm.points[INDEX_TIP].xy();
    let p9 = lm.points[MIDDLE_MCP].xy();
    let p12 = lm.points[MIDDLE_TIP].xy();
    let p16 = lm.points[RING_TIP].xy();
    let p17 = lm.points[PINKY_MCP].xy();

    let dip_ratio = p4.distance(p7) * inv_s;
    let pip_ratio = p4.distance(p6) * inv_s;

    // 0..=3: Thumb-to-finger XY distances
    out[0] = pinch.index;
    out[1] = dip_ratio;
    out[2] = pinch.middle;
    out[3] = pinch.ring;

    // 4..=7: Extension ratios [Index, Middle, Ring, Pinky]
    out[4] = ext[0];
    out[5] = ext[1];
    out[6] = ext[2];
    out[7] = ext[3];

    // 8..=11: PIP bend cosines
    out[8] = joint_cos(
        lm.points[INDEX_MCP].xy(),
        lm.points[INDEX_PIP].xy(),
        lm.points[INDEX_DIP].xy(),
    );
    out[9] = joint_cos(
        lm.points[MIDDLE_MCP].xy(),
        lm.points[MIDDLE_PIP].xy(),
        lm.points[MIDDLE_DIP].xy(),
    );
    out[10] = joint_cos(
        lm.points[RING_MCP].xy(),
        lm.points[RING_PIP].xy(),
        lm.points[RING_DIP].xy(),
    );
    out[11] = joint_cos(
        lm.points[PINKY_MCP].xy(),
        lm.points[PINKY_PIP].xy(),
        lm.points[PINKY_DIP].xy(),
    );

    // 12..=15: Thumb kinematics
    out[12] = lm.thumb_extension_ratio();
    out[13] = lm.thumb_index_mcp_ratio();
    out[14] = joint_cos(
        lm.points[THUMB_MCP].xy(),
        lm.points[THUMB_IP].xy(),
        lm.points[THUMB_TIP].xy(),
    );
    out[15] = pip_ratio;

    // 16..=19: Inter-finger spreads and Left-vs-Right dominance differentials
    out[16] = pinch.index - pinch.middle;
    out[17] = dip_ratio - pinch.middle;
    out[18] = lm.index_middle_spread();
    out[19] = p12.distance(p16) * inv_s;

    // 20..=23: Handedness-canonical palm-frame projections
    let up_raw = p9 - p0;
    let palm_up = up_raw * (1.0 / up_raw.length().max(1e-5));
    let hand_sign = if lm.is_right_hand { 1.0 } else { -1.0 };
    let palm_right = Vec2::new(-palm_up.y * hand_sign, palm_up.x * hand_sign);
    let thumb_to_idx = (p8 - p4) * inv_s;
    let thumb_to_mid = (p12 - p4) * inv_s;
    out[20] = dot2(thumb_to_idx, palm_right);
    out[21] = dot2(thumb_to_idx, palm_up);
    out[22] = dot2(thumb_to_mid, palm_right);
    out[23] = dot2(thumb_to_mid, palm_up);

    // 24..=27: Perspective aspect ratio & depth cues (fallback cleanly when z == 0 or world None)
    let pw = p5.distance(p17) * inv_s;
    let (wp_idx, wp_mid) = match lm.world_pinch_ratios() {
        Some(wp) => (wp.index, wp.middle),
        None => (pinch.index, pinch.middle),
    };
    out[24] = pw;
    out[25] = (lm.points[MIDDLE_MCP].z - lm.points[WRIST].z) * inv_s;
    out[26] = wp_idx;
    out[27] = wp_mid;

    // 28..=31: Forward curl foreshortening & finger curl contrast
    out[28] = p8.distance(p6) * inv_s;
    out[29] = p4.distance(p5) * inv_s;
    out[30] = ext[0] - ext[1];
    out[31] = (p8.distance(p0) - p5.distance(p0)) * inv_s;

    for v in &mut out {
        *v = clamp_finite(*v, -4.0, 4.0, 0.0);
    }
    out
}

/// Fits a calibrated 3-class (`Open`, `LeftPinch`, `RightPinch`) `[32 -> 16 -> 3]` MLP
/// purely in Rust over captured frames (`< 80 ms` local fit on CPU), tagged as `MediaPipe`.
pub fn fit_personal_click_profile(
    open_samples: &[HandLandmarks],
    left_samples: &[HandLandmarks],
    right_samples: &[HandLandmarks],
) -> Result<(PersonalClickProfile, CalibrationFitSummary), CalibrationFitError> {
    fit_personal_click_profile_for_backend(
        open_samples,
        left_samples,
        right_samples,
        LandmarkBackend::MediaPipe,
    )
}

/// Fits a calibrated 3-class (`Open`, `LeftPinch`, `RightPinch`) `[32 -> 16 -> 3]` MLP
/// tagged for the active Stage-2 landmark backend so scale-mismatched profiles never cross-fire.
pub fn fit_personal_click_profile_for_backend(
    open_samples: &[HandLandmarks],
    left_samples: &[HandLandmarks],
    right_samples: &[HandLandmarks],
    model_backend: LandmarkBackend,
) -> Result<(PersonalClickProfile, CalibrationFitSummary), CalibrationFitError> {
    let start = Instant::now();

    let open_clean = collect_subsampled_features(open_samples, MAX_SAMPLES_PER_CLASS_FIT);
    let left_clean = collect_subsampled_features(left_samples, MAX_SAMPLES_PER_CLASS_FIT);
    let right_clean = collect_subsampled_features(right_samples, MAX_SAMPLES_PER_CLASS_FIT);

    if open_clean.len() < MIN_CALIBRATION_SAMPLES_PER_CLASS
        || left_clean.len() < MIN_CALIBRATION_SAMPLES_PER_CLASS
        || right_clean.len() < MIN_CALIBRATION_SAMPLES_PER_CLASS
    {
        return Err(CalibrationFitError::InsufficientSamples {
            open: open_clean.len(),
            left: left_clean.len(),
            right: right_clean.len(),
        });
    }

    let sample_counts = [open_clean.len(), left_clean.len(), right_clean.len()];
    let mut xs: Vec<[f32; PERSONAL_FEATURE_DIM]> = Vec::with_capacity(sample_counts.iter().sum());
    let mut ys: Vec<usize> = Vec::with_capacity(xs.capacity());
    let mut class_weights = [1.0_f32; PERSONAL_CLASS_COUNT];
    let avg_count = (sample_counts[0] + sample_counts[1] + sample_counts[2]) as f32 / 3.0;
    for c in 0..PERSONAL_CLASS_COUNT {
        class_weights[c] = (avg_count / sample_counts[c] as f32).clamp(0.5, 2.0);
    }

    for (class_idx, group) in [open_clean, left_clean, right_clean]
        .into_iter()
        .enumerate()
    {
        for f in group {
            xs.push(f);
            ys.push(class_idx);
        }
    }

    let mut raw_class_means = [[0.0_f32; PERSONAL_FEATURE_DIM]; PERSONAL_CLASS_COUNT];
    for (row, &label) in xs.iter().zip(ys.iter()) {
        for j in 0..PERSONAL_FEATURE_DIM {
            raw_class_means[label][j] += row[j];
        }
    }
    for c in 0..PERSONAL_CLASS_COUNT {
        let inv_c = 1.0 / sample_counts[c] as f32;
        for m in &mut raw_class_means[c] {
            *m *= inv_c;
        }
    }
    let min_centroid_gap = [(0usize, 1usize), (0, 2), (1, 2)]
        .into_iter()
        .map(|(a, b)| {
            raw_class_means[a]
                .iter()
                .zip(raw_class_means[b].iter())
                .map(|(&va, &vb)| (va - vb) * (va - vb))
                .sum::<f32>()
                .sqrt()
        })
        .fold(f32::INFINITY, f32::min);
    if min_centroid_gap < MIN_CALIBRATION_CENTROID_GAP {
        return Err(CalibrationFitError::LowSeparation {
            accuracy_pct: 0,
            min_class_pct: 0,
        });
    }

    let n = xs.len() as f32;
    let mut mean = [0.0_f32; PERSONAL_FEATURE_DIM];
    for row in &xs {
        for j in 0..PERSONAL_FEATURE_DIM {
            mean[j] += row[j];
        }
    }
    for m in &mut mean {
        *m /= n;
    }

    let mut var = [0.0_f32; PERSONAL_FEATURE_DIM];
    for row in &xs {
        for j in 0..PERSONAL_FEATURE_DIM {
            let d = row[j] - mean[j];
            var[j] += d * d;
        }
    }
    let mut inv_std = [1.0_f32; PERSONAL_FEATURE_DIM];
    for j in 0..PERSONAL_FEATURE_DIM {
        let std = (var[j] / n).sqrt().max(0.08);
        inv_std[j] = 1.0 / std;
    }

    for row in &mut xs {
        for j in 0..PERSONAL_FEATURE_DIM {
            row[j] = clamp_finite((row[j] - mean[j]) * inv_std[j], -6.0, 6.0, 0.0);
        }
    }

    let mut w1 = init_w1();
    let mut b1 = [0.0_f32; PERSONAL_HIDDEN_DIM];
    let mut w2 = init_w2();
    let mut b2 = [0.0_f32; PERSONAL_CLASS_COUNT];

    let mut adam = AdamBuffers::default();
    let inv_n = 1.0 / n;
    let lr = 0.06_f32;
    let l2 = 1e-3_f32;

    for epoch in 1..=FIT_EPOCHS {
        let mut dw1 = [[0.0_f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM];
        let mut db1 = [0.0_f32; PERSONAL_HIDDEN_DIM];
        let mut dw2 = [[0.0_f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT];
        let mut db2 = [0.0_f32; PERSONAL_CLASS_COUNT];
        let mut total_loss = 0.0_f32;
        let mut correct = 0usize;

        for (x, &label) in xs.iter().zip(ys.iter()) {
            let (z1, a1, probs) = mlp_forward(x, &w1, &b1, &w2, &b2);
            let pred = argmax3(probs);
            if pred == label {
                correct += 1;
            }
            let cw = class_weights[label];
            total_loss -= cw * probs[label].max(1e-6).ln();

            let mut dlogits = [0.0_f32; PERSONAL_CLASS_COUNT];
            for c in 0..PERSONAL_CLASS_COUNT {
                let target = if c == label { 1.0 } else { 0.0 };
                let g = cw * (probs[c] - target) * inv_n;
                dlogits[c] = g;
                db2[c] += g;
                for h in 0..PERSONAL_HIDDEN_DIM {
                    dw2[c][h] += g * a1[h];
                }
            }

            for h in 0..PERSONAL_HIDDEN_DIM {
                if z1[h] <= 0.0 {
                    continue;
                }
                let mut dh = 0.0_f32;
                for c in 0..PERSONAL_CLASS_COUNT {
                    dh += dlogits[c] * w2[c][h];
                }
                db1[h] += dh;
                for j in 0..PERSONAL_FEATURE_DIM {
                    dw1[h][j] += dh * x[j];
                }
            }
        }

        let epoch_acc = correct as f32 * inv_n;
        let avg_loss = total_loss * inv_n;
        adam.step(
            epoch, lr, l2, &mut w1, &mut b1, &mut w2, &mut b2, &dw1, &db1, &dw2, &db2,
        );

        if epoch >= 30 && avg_loss < 0.04 && epoch_acc >= 0.995 {
            break;
        }
    }

    let mut total_correct = 0usize;
    let mut class_totals = [0usize; PERSONAL_CLASS_COUNT];
    let mut class_correct = [0usize; PERSONAL_CLASS_COUNT];
    for (x, &label) in xs.iter().zip(ys.iter()) {
        let (_, _, probs) = mlp_forward(x, &w1, &b1, &w2, &b2);
        class_totals[label] += 1;
        if argmax3(probs) == label {
            total_correct += 1;
            class_correct[label] += 1;
        }
    }
    let final_acc = total_correct as f32 * inv_n;
    let min_class_recall = (0..PERSONAL_CLASS_COUNT)
        .map(|c| class_correct[c] as f32 / class_totals[c].max(1) as f32)
        .fold(1.0_f32, f32::min);
    if final_acc < MIN_CALIBRATION_TRAIN_ACCURACY || min_class_recall < MIN_CALIBRATION_CLASS_RECALL
    {
        return Err(CalibrationFitError::LowSeparation {
            accuracy_pct: (final_acc * 100.0).round() as u32,
            min_class_pct: (min_class_recall * 100.0).round() as u32,
        });
    }

    let profile = PersonalClickProfile {
        version: 1,
        model_backend,
        train_accuracy: final_acc,
        sample_counts,
        feature_mean: mean,
        feature_inv_std: inv_std,
        w1,
        b1,
        w2,
        b2,
    };
    let summary = CalibrationFitSummary {
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        train_accuracy: final_acc,
        sample_counts,
    };
    Ok((profile, summary))
}

fn collect_subsampled_features(
    samples: &[HandLandmarks],
    cap: usize,
) -> Vec<[f32; PERSONAL_FEATURE_DIM]> {
    let valid: Vec<&HandLandmarks> = samples
        .iter()
        .filter(|lm| lm.is_finite() && lm.confidence >= 0.50)
        .collect();
    // Longer multi-second captures include an initial transition window from the prior pose;
    // trim the leading 25% warmup once >= 28 frames exist while leaving short fixtures intact.
    let skip = if valid.len() >= 28 {
        (valid.len() / 4).min(
            valid
                .len()
                .saturating_sub(MIN_CALIBRATION_SAMPLES_PER_CLASS),
        )
    } else {
        0
    };
    let steady = &valid[skip..];
    if steady.len() <= cap {
        return steady.iter().copied().map(extract_click_features).collect();
    }
    let mut out = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = (i * (steady.len() - 1)) / (cap - 1);
        out.push(extract_click_features(steady[idx]));
    }
    out
}

#[inline]
fn mlp_forward(
    x: &[f32; PERSONAL_FEATURE_DIM],
    w1: &[[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
    b1: &[f32; PERSONAL_HIDDEN_DIM],
    w2: &[[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
    b2: &[f32; PERSONAL_CLASS_COUNT],
) -> (
    [f32; PERSONAL_HIDDEN_DIM],
    [f32; PERSONAL_HIDDEN_DIM],
    [f32; PERSONAL_CLASS_COUNT],
) {
    let mut z1 = [0.0_f32; PERSONAL_HIDDEN_DIM];
    let mut a1 = [0.0_f32; PERSONAL_HIDDEN_DIM];
    for h in 0..PERSONAL_HIDDEN_DIM {
        let mut acc = b1[h];
        for j in 0..PERSONAL_FEATURE_DIM {
            acc += w1[h][j] * x[j];
        }
        z1[h] = acc;
        a1[h] = if acc > 0.0 && acc.is_finite() {
            acc
        } else {
            0.0
        };
    }

    let mut logits = [0.0_f32; PERSONAL_CLASS_COUNT];
    for (c, out_l) in logits.iter_mut().enumerate() {
        let mut acc = b2[c];
        for h in 0..PERSONAL_HIDDEN_DIM {
            acc += w2[c][h] * a1[h];
        }
        *out_l = clamp_finite(acc, -30.0, 30.0, 0.0);
    }
    (z1, a1, softmax3(logits))
}

#[inline]
fn dot2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.x + a.y * b.y
}

#[inline]
fn joint_cos(prev: Vec2, pivot: Vec2, next: Vec2) -> f32 {
    let a = prev - pivot;
    let b = next - pivot;
    let denom = (a.length() * b.length()).max(1e-5);
    (dot2(a, b) / denom).clamp(-1.0, 1.0)
}

#[inline]
fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let max_l = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - max_l).exp();
    let e1 = (logits[1] - max_l).exp();
    let e2 = (logits[2] - max_l).exp();
    let inv = 1.0 / (e0 + e1 + e2).max(1e-9);
    [e0 * inv, e1 * inv, e2 * inv]
}

#[inline]
fn argmax3(probs: [f32; 3]) -> usize {
    if probs[1] >= probs[0] && probs[1] >= probs[2] {
        1
    } else if probs[2] >= probs[0] && probs[2] >= probs[1] {
        2
    } else {
        0
    }
}

fn pseudo_unit(seed: u64) -> f32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
}

fn init_w1() -> [[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM] {
    let scale = (2.0 / PERSONAL_FEATURE_DIM as f32).sqrt();
    let mut w = [[0.0_f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM];
    for (h, row) in w.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let idx = (h * PERSONAL_FEATURE_DIM + j + 1) as u64;
            *cell = pseudo_unit(idx) * scale;
        }
    }
    w
}

fn init_w2() -> [[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT] {
    let scale = (1.0 / PERSONAL_HIDDEN_DIM as f32).sqrt();
    let mut w = [[0.0_f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT];
    for (c, row) in w.iter_mut().enumerate() {
        for (h, cell) in row.iter_mut().enumerate() {
            let idx = (10_000 + c * PERSONAL_HIDDEN_DIM + h) as u64;
            *cell = pseudo_unit(idx) * scale;
        }
    }
    w
}

#[derive(Clone)]
struct AdamBuffers {
    m_w1: [[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
    v_w1: [[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
    m_b1: [f32; PERSONAL_HIDDEN_DIM],
    v_b1: [f32; PERSONAL_HIDDEN_DIM],
    m_w2: [[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
    v_w2: [[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
    m_b2: [f32; PERSONAL_CLASS_COUNT],
    v_b2: [f32; PERSONAL_CLASS_COUNT],
}

impl Default for AdamBuffers {
    fn default() -> Self {
        Self {
            m_w1: [[0.0; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
            v_w1: [[0.0; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
            m_b1: [0.0; PERSONAL_HIDDEN_DIM],
            v_b1: [0.0; PERSONAL_HIDDEN_DIM],
            m_w2: [[0.0; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
            v_w2: [[0.0; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
            m_b2: [0.0; PERSONAL_CLASS_COUNT],
            v_b2: [0.0; PERSONAL_CLASS_COUNT],
        }
    }
}

impl AdamBuffers {
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        epoch: usize,
        lr: f32,
        l2: f32,
        w1: &mut [[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
        b1: &mut [f32; PERSONAL_HIDDEN_DIM],
        w2: &mut [[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
        b2: &mut [f32; PERSONAL_CLASS_COUNT],
        dw1: &[[f32; PERSONAL_FEATURE_DIM]; PERSONAL_HIDDEN_DIM],
        db1: &[f32; PERSONAL_HIDDEN_DIM],
        dw2: &[[f32; PERSONAL_HIDDEN_DIM]; PERSONAL_CLASS_COUNT],
        db2: &[f32; PERSONAL_CLASS_COUNT],
    ) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-7;
        let t = epoch as i32;
        let bc1 = 1.0 / (1.0 - B1.powi(t)).max(1e-6);
        let bc2 = 1.0 / (1.0 - B2.powi(t)).max(1e-6);

        let update = |param: &mut f32, grad: f32, m: &mut f32, v: &mut f32| {
            *m = B1 * *m + (1.0 - B1) * grad;
            *v = B2 * *v + (1.0 - B2) * grad * grad;
            let m_hat = *m * bc1;
            let v_hat = *v * bc2;
            *param -= lr * m_hat / (v_hat.sqrt() + EPS);
        };

        for h in 0..PERSONAL_HIDDEN_DIM {
            update(&mut b1[h], db1[h], &mut self.m_b1[h], &mut self.v_b1[h]);
            for j in 0..PERSONAL_FEATURE_DIM {
                let g = dw1[h][j] + l2 * w1[h][j];
                update(&mut w1[h][j], g, &mut self.m_w1[h][j], &mut self.v_w1[h][j]);
            }
        }
        for c in 0..PERSONAL_CLASS_COUNT {
            update(&mut b2[c], db2[c], &mut self.m_b2[c], &mut self.v_b2[c]);
            for h in 0..PERSONAL_HIDDEN_DIM {
                let g = dw2[c][h] + l2 * w2[c][h];
                update(&mut w2[c][h], g, &mut self.m_w2[c][h], &mut self.v_w2[c][h]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landmarks::PINKY_TIP;
    use crate::math::Vec3;

    fn sample_hand(scale: f32, right_hand: bool) -> HandLandmarks {
        let mut pts = [Vec3::ZERO; 21];
        let dir = if right_hand { 1.0 } else { -1.0 };
        let wrist = Vec2::new(0.5, 0.7);
        pts[WRIST] = Vec3::new(wrist.x, wrist.y, 0.0);
        pts[MIDDLE_MCP] = Vec3::new(wrist.x, wrist.y - scale, 0.0);
        pts[INDEX_MCP] = Vec3::new(wrist.x - 0.25 * dir * scale, wrist.y - 0.9 * scale, 0.0);
        pts[RING_MCP] = Vec3::new(wrist.x + 0.22 * dir * scale, wrist.y - 0.85 * scale, 0.0);
        pts[PINKY_MCP] = Vec3::new(wrist.x + 0.40 * dir * scale, wrist.y - 0.75 * scale, 0.0);
        pts[THUMB_MCP] = Vec3::new(wrist.x - 0.40 * dir * scale, wrist.y - 0.50 * scale, 0.0);
        pts[THUMB_IP] = Vec3::new(wrist.x - 0.55 * dir * scale, wrist.y - 0.80 * scale, 0.0);
        pts[THUMB_TIP] = Vec3::new(wrist.x - 0.65 * dir * scale, wrist.y - 1.10 * scale, 0.0);
        pts[INDEX_PIP] = Vec3::new(wrist.x - 0.25 * dir * scale, wrist.y - 1.35 * scale, 0.0);
        pts[INDEX_DIP] = Vec3::new(wrist.x - 0.25 * dir * scale, wrist.y - 1.65 * scale, 0.0);
        pts[INDEX_TIP] = Vec3::new(wrist.x - 0.25 * dir * scale, wrist.y - 1.90 * scale, 0.0);
        pts[MIDDLE_PIP] = Vec3::new(wrist.x, wrist.y - 1.45 * scale, 0.0);
        pts[MIDDLE_DIP] = Vec3::new(wrist.x, wrist.y - 1.75 * scale, 0.0);
        pts[MIDDLE_TIP] = Vec3::new(wrist.x, wrist.y - 2.00 * scale, 0.0);
        pts[RING_PIP] = Vec3::new(wrist.x + 0.22 * dir * scale, wrist.y - 1.35 * scale, 0.0);
        pts[RING_DIP] = Vec3::new(wrist.x + 0.22 * dir * scale, wrist.y - 1.65 * scale, 0.0);
        pts[RING_TIP] = Vec3::new(wrist.x + 0.22 * dir * scale, wrist.y - 1.90 * scale, 0.0);
        pts[PINKY_PIP] = Vec3::new(wrist.x + 0.40 * dir * scale, wrist.y - 1.20 * scale, 0.0);
        pts[PINKY_DIP] = Vec3::new(wrist.x + 0.40 * dir * scale, wrist.y - 1.40 * scale, 0.0);
        pts[PINKY_TIP] = Vec3::new(wrist.x + 0.40 * dir * scale, wrist.y - 1.60 * scale, 0.0);
        HandLandmarks {
            points: pts,
            world_points: None,
            confidence: 0.98,
            is_right_hand: right_hand,
        }
    }

    #[test]
    fn extract_click_features_is_scale_and_handedness_invariant() {
        let small_right = sample_hand(0.10, true);
        let big_left = sample_hand(0.24, false);
        let f_sr = extract_click_features(&small_right);
        let f_bl = extract_click_features(&big_left);
        for (i, (&a, &b)) in f_sr.iter().zip(f_bl.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "feature {i} varied across scale/handedness: right={a}, left={b}"
            );
        }
    }

    #[test]
    fn fit_rejects_insufficient_samples() {
        let h = sample_hand(0.16, true);
        let small = vec![h; 5];
        let full = vec![h; 15];
        let err =
            fit_personal_click_profile(&small, &full, &full).expect_err("must reject < 12 samples");
        assert!(matches!(
            err,
            CalibrationFitError::InsufficientSamples { .. }
        ));
    }

    #[test]
    fn fit_rejects_degenerate_or_unseparated_classes() {
        let same = sample_hand(0.16, true);
        let open = vec![same; 16];
        let left = vec![same; 16];
        let right = vec![same; 16];
        let err = fit_personal_click_profile(&open, &left, &right)
            .expect_err("identical open/left/right samples must be rejected by separation gate");
        assert!(matches!(err, CalibrationFitError::LowSeparation { .. }));
    }

    #[test]
    fn profile_backend_tag_defaults_to_mediapipe_and_round_trips() {
        let open: Vec<_> = (0..15)
            .map(|i| sample_hand(0.15 + i as f32 * 0.001, true))
            .collect();
        let mut left = open.clone();
        for lm in &mut left {
            lm.points[THUMB_TIP] = Vec3::new(
                lm.points[INDEX_TIP].x - 0.01,
                lm.points[INDEX_TIP].y + 0.01,
                0.0,
            );
        }
        let mut right = open.clone();
        for lm in &mut right {
            lm.points[THUMB_TIP] =
                Vec3::new(lm.points[MIDDLE_TIP].x, lm.points[MIDDLE_TIP].y + 0.01, 0.0);
        }

        let (profile, _) =
            fit_personal_click_profile_for_backend(&open, &left, &right, LandmarkBackend::HandNet)
                .expect("fit hand_net profile");
        assert_eq!(profile.model_backend, LandmarkBackend::HandNet);
        let serialized = profile.to_toml_string().expect("serialize profile");
        assert!(serialized.contains("model_backend = \"hand_net\""));
        let decoded = PersonalClickProfile::from_toml_str(&serialized).expect("decode profile");
        assert_eq!(decoded.model_backend, LandmarkBackend::HandNet);

        // Legacy TOML without `model_backend` must default to MediaPipe.
        let legacy = serialized.replace("model_backend = \"hand_net\"\n", "");
        let legacy_decoded = PersonalClickProfile::from_toml_str(&legacy).expect("decode legacy");
        assert_eq!(legacy_decoded.model_backend, LandmarkBackend::MediaPipe);
    }
}

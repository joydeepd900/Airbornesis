//! Production & dev-bench Path C (`Airbornesis-HandNet`) multi-task ONNX runner.
//!
//! Contract (verified in Block C4 Step 1-2):
//! - Input:  `input` `[1, 3, 192, 192]` `f32` `NCHW` RGB in `[0.0, 1.0]`
//! - Outputs (exact order):
//!   0. `simcc_x`       `[1, 21, 384]` `f32` (`b / 2.0` crop px)
//!   1. `simcc_y`       `[1, 21, 384]` `f32` (`b / 2.0` crop px)
//!   2. `rel_z`         `[1, 21]`      `f32` (wrist-subtracted MediaPipe crop-relative depth `z/224`)
//!   3. `presence`      `[1, 1]`       `f32` (raw logit; gate strictly on sigmoid >= 0.5)
//!   4. `handedness`    `[1, 1]`       `f32` (raw logit; matches MediaPipe polarity directly)
//!   5. `action_logits` `[1, 10]`      `f32` (ordered `CLASS_NAMES`; never overrides presence)

use std::path::Path;

use airbornesis_core::{ACTION_HEAD_NUM_CLASSES, ComputeConfig, HandLandmarks, Vec3};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef, ValueType};

use crate::error::VisionError;
use crate::preprocess::{HandRoi, warp_roi_rgb24_nchw_f32};
use crate::session::{ModelSource, build_session_with_ep};

pub const HAND_NET_INPUT_SIZE: usize = 192;
pub const HAND_NET_TENSOR_LEN: usize = 3 * HAND_NET_INPUT_SIZE * HAND_NET_INPUT_SIZE;
pub const HAND_NET_NUM_CLASSES: usize = ACTION_HEAD_NUM_CLASSES;
pub const HAND_NET_NUM_KEYPOINTS: usize = 21;
pub const HAND_NET_SIMCC_BINS: usize = 384;
pub const HAND_NET_SIMCC_LEN: usize = HAND_NET_NUM_KEYPOINTS * HAND_NET_SIMCC_BINS;
pub const HAND_NET_PRESENCE_THRESHOLD: f32 = 0.50;
pub const HAND_NET_SOFT_ARGMAX_RADIUS: usize = 3;
pub const HAND_NET_SOFT_ARGMAX_TAU: f32 = 0.5;

const HAND_NET_OUTPUT_SPECS: [(&str, &[i64]); 6] = [
    ("simcc_x", &[1, 21, 384]),
    ("simcc_y", &[1, 21, 384]),
    ("rel_z", &[1, 21]),
    ("presence", &[1, 1]),
    ("handedness", &[1, 1]),
    ("action_logits", &[1, 10]),
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimccDecodeMode {
    Argmax,
    LocalSoftArgmax { radius: usize, tau: f32 },
}

impl Default for SimccDecodeMode {
    fn default() -> Self {
        Self::LocalSoftArgmax {
            radius: HAND_NET_SOFT_ARGMAX_RADIUS,
            tau: HAND_NET_SOFT_ARGMAX_TAU,
        }
    }
}

/// Reusable preallocated output buffer to avoid per-frame heap allocations in hot loops.
#[derive(Debug, Clone)]
pub struct HandNetRawOutput {
    pub simcc_x: Vec<f32>,
    pub simcc_y: Vec<f32>,
    pub rel_z: [f32; HAND_NET_NUM_KEYPOINTS],
    pub presence_logit: f32,
    pub handedness_logit: f32,
    pub action_logits: [f32; HAND_NET_NUM_CLASSES],
}

impl Default for HandNetRawOutput {
    fn default() -> Self {
        Self {
            simcc_x: vec![0.0_f32; HAND_NET_SIMCC_LEN],
            simcc_y: vec![0.0_f32; HAND_NET_SIMCC_LEN],
            rel_z: [0.0_f32; HAND_NET_NUM_KEYPOINTS],
            presence_logit: 0.0,
            handedness_logit: 0.0,
            action_logits: [0.0_f32; HAND_NET_NUM_CLASSES],
        }
    }
}

#[derive(Debug, Clone)]
pub struct HandNetResult {
    pub landmarks: HandLandmarks,
    pub crop_points_px: [(f32, f32); HAND_NET_NUM_KEYPOINTS],
    pub presence_prob: f32,
    pub present: bool,
    pub handedness_prob: f32,
    pub action_probs: [f32; HAND_NET_NUM_CLASSES],
    pub action_class: usize,
    pub action_conf: f32,
}

/// Runner for static `[1, 3, 192, 192]` multi-task `Airbornesis-HandNet` ONNX models.
pub struct HandNetSession {
    session: Session,
    input_buf: Vec<f32>,
    raw_buf: HandNetRawOutput,
    active_provider: String,
}

impl HandNetSession {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<Self, VisionError> {
        if !model_path.is_file() {
            return Err(VisionError::InvalidFrame(format!(
                "HandNet ONNX model not found at '{}'",
                model_path.display()
            )));
        }
        let threads = intra_threads.clamp(1, 16);
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?
            .commit_from_file(model_path)?;

        validate_hand_net_io(&session)?;
        Ok(Self {
            session,
            input_buf: vec![0.0_f32; HAND_NET_TENSOR_LEN],
            raw_buf: HandNetRawOutput::default(),
            active_provider: "CPU".to_string(),
        })
    }

    pub(crate) fn load_from_source(
        env: &Environment,
        source: ModelSource<'_>,
        compute: &ComputeConfig,
    ) -> Result<Self, VisionError> {
        let (session, active_provider) = build_session_with_ep(env, source, compute)?;
        validate_hand_net_io(&session)?;
        Ok(Self {
            session,
            input_buf: vec![0.0_f32; HAND_NET_TENSOR_LEN],
            raw_buf: HandNetRawOutput::default(),
            active_provider,
        })
    }

    #[must_use]
    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    pub fn run_nchw_raw(
        &mut self,
        input: &[f32],
        out: &mut HandNetRawOutput,
    ) -> Result<(), VisionError> {
        if input.len() != HAND_NET_TENSOR_LEN {
            return Err(VisionError::ShapeMismatch {
                expected: format!("{HAND_NET_TENSOR_LEN} floats ([1, 3, 192, 192] NCHW)"),
                actual: format!("{} floats", input.len()),
            });
        }
        if out.simcc_x.len() != HAND_NET_SIMCC_LEN || out.simcc_y.len() != HAND_NET_SIMCC_LEN {
            return Err(VisionError::ShapeMismatch {
                expected: format!("{HAND_NET_SIMCC_LEN} SimCC floats per axis"),
                actual: format!("x={}, y={}", out.simcc_x.len(), out.simcc_y.len()),
            });
        }

        let input_tensor = TensorRef::from_array_view((
            [1usize, 3usize, HAND_NET_INPUT_SIZE, HAND_NET_INPUT_SIZE],
            input,
        ))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        let (_, sx) = outputs[0].try_extract_tensor::<f32>()?;
        let (_, sy) = outputs[1].try_extract_tensor::<f32>()?;
        let (_, rz) = outputs[2].try_extract_tensor::<f32>()?;
        let (_, pres) = outputs[3].try_extract_tensor::<f32>()?;
        let (_, hand) = outputs[4].try_extract_tensor::<f32>()?;
        let (_, act) = outputs[5].try_extract_tensor::<f32>()?;

        if sx.len() < HAND_NET_SIMCC_LEN
            || sy.len() < HAND_NET_SIMCC_LEN
            || rz.len() < HAND_NET_NUM_KEYPOINTS
            || pres.is_empty()
            || hand.is_empty()
            || act.len() < HAND_NET_NUM_CLASSES
        {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: "one or more output tensors were shorter than contract".to_string(),
            });
        }

        out.simcc_x.copy_from_slice(&sx[..HAND_NET_SIMCC_LEN]);
        out.simcc_y.copy_from_slice(&sy[..HAND_NET_SIMCC_LEN]);
        out.rel_z.copy_from_slice(&rz[..HAND_NET_NUM_KEYPOINTS]);
        out.presence_logit = pres[0];
        out.handedness_logit = hand[0];
        out.action_logits
            .copy_from_slice(&act[..HAND_NET_NUM_CLASSES]);
        Ok(())
    }

    /// Runs warp + inference + decoding for one unmirrored camera frame & `HandRoi`.
    pub fn estimate_unmirrored(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        roi: &HandRoi,
        decode_mode: SimccDecodeMode,
    ) -> Result<HandNetResult, VisionError> {
        warp_roi_rgb24_nchw_f32(
            rgb,
            width,
            height,
            roi,
            HAND_NET_INPUT_SIZE,
            &mut self.input_buf,
        )?;
        let input_tensor = TensorRef::from_array_view((
            [1usize, 3usize, HAND_NET_INPUT_SIZE, HAND_NET_INPUT_SIZE],
            self.input_buf.as_slice(),
        ))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        let (_, sx) = outputs[0].try_extract_tensor::<f32>()?;
        let (_, sy) = outputs[1].try_extract_tensor::<f32>()?;
        let (_, rz) = outputs[2].try_extract_tensor::<f32>()?;
        let (_, pres) = outputs[3].try_extract_tensor::<f32>()?;
        let (_, hand) = outputs[4].try_extract_tensor::<f32>()?;
        let (_, act) = outputs[5].try_extract_tensor::<f32>()?;

        if sx.len() < HAND_NET_SIMCC_LEN
            || sy.len() < HAND_NET_SIMCC_LEN
            || rz.len() < HAND_NET_NUM_KEYPOINTS
            || pres.is_empty()
            || hand.is_empty()
            || act.len() < HAND_NET_NUM_CLASSES
        {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: "one or more output tensors were shorter than contract".to_string(),
            });
        }

        self.raw_buf
            .simcc_x
            .copy_from_slice(&sx[..HAND_NET_SIMCC_LEN]);
        self.raw_buf
            .simcc_y
            .copy_from_slice(&sy[..HAND_NET_SIMCC_LEN]);
        self.raw_buf
            .rel_z
            .copy_from_slice(&rz[..HAND_NET_NUM_KEYPOINTS]);
        self.raw_buf.presence_logit = pres[0];
        self.raw_buf.handedness_logit = hand[0];
        self.raw_buf
            .action_logits
            .copy_from_slice(&act[..HAND_NET_NUM_CLASSES]);

        decode_hand_net_result(&self.raw_buf, roi, width, height, decode_mode)
    }

    /// Accesses the last raw buffer from `estimate_unmirrored` (zero-copy comparison).
    #[must_use]
    pub fn last_raw(&self) -> &HandNetRawOutput {
        &self.raw_buf
    }
}

pub fn decode_hand_net_result(
    raw: &HandNetRawOutput,
    roi: &HandRoi,
    img_width: u32,
    img_height: u32,
    decode_mode: SimccDecodeMode,
) -> Result<HandNetResult, VisionError> {
    if img_width == 0 || img_height == 0 {
        return Err(VisionError::InvalidFrame(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    let crop_points_px = decode_simcc_2d(&raw.simcc_x, &raw.simcc_y, decode_mode);
    let inv_w = 1.0 / img_width as f32;
    let inv_h = 1.0 / img_height as f32;
    let mut points = [Vec3::ZERO; HAND_NET_NUM_KEYPOINTS];
    for i in 0..HAND_NET_NUM_KEYPOINTS {
        let (u, v) = crop_points_px[i];
        let proj = roi.unproject_pixel_sized(u, v, HAND_NET_INPUT_SIZE);
        points[i] = Vec3::new(proj.x * inv_w, proj.y * inv_h, raw.rel_z[i]);
    }

    let presence_prob = sigmoid(raw.presence_logit);
    // Verified in Block C4 Step 2: HandNet polarity matches MediaPipe directly (26/30, phys 28/30).
    let handedness_prob = sigmoid(raw.handedness_logit);
    let action_probs = softmax_probs(&raw.action_logits);
    let (action_class, action_conf) = argmax_prob(&action_probs);

    // Presence gating strictly uses `presence_prob`, never `action_class == 9` (`no_hand`).
    let present = presence_prob >= HAND_NET_PRESENCE_THRESHOLD;

    Ok(HandNetResult {
        landmarks: HandLandmarks {
            points,
            world_points: None,
            confidence: presence_prob,
            is_right_hand: handedness_prob >= 0.5,
        },
        crop_points_px,
        presence_prob,
        present,
        handedness_prob,
        action_probs,
        action_class,
        action_conf,
    })
}

#[must_use]
pub fn softmax_probs(logits: &[f32; HAND_NET_NUM_CLASSES]) -> [f32; HAND_NET_NUM_CLASSES] {
    let mut max_val = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return [0.0; HAND_NET_NUM_CLASSES];
    }
    let mut probs = [0.0_f32; HAND_NET_NUM_CLASSES];
    let mut sum = 0.0_f32;
    for (dst, &v) in probs.iter_mut().zip(logits.iter()) {
        let e = (v - max_val).exp();
        *dst = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

fn argmax_prob(probs: &[f32; HAND_NET_NUM_CLASSES]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_val = probs[0];
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > best_val {
            best_val = p;
            best_idx = i;
        }
    }
    (best_idx, best_val)
}

#[must_use]
pub fn decode_simcc_2d(
    simcc_x: &[f32],
    simcc_y: &[f32],
    mode: SimccDecodeMode,
) -> [(f32, f32); HAND_NET_NUM_KEYPOINTS] {
    let mut out = [(0.0_f32, 0.0_f32); HAND_NET_NUM_KEYPOINTS];
    for (j, slot) in out.iter_mut().enumerate() {
        let start = j * HAND_NET_SIMCC_BINS;
        let end = start + HAND_NET_SIMCC_BINS;
        let x = decode_simcc_axis(&simcc_x[start..end], mode);
        let y = decode_simcc_axis(&simcc_y[start..end], mode);
        *slot = (x, y);
    }
    out
}

#[must_use]
pub fn decode_simcc_axis(bins: &[f32], mode: SimccDecodeMode) -> f32 {
    if bins.is_empty() {
        return 0.0;
    }
    let mut peak = 0usize;
    let mut peak_val = f32::NEG_INFINITY;
    for (i, &v) in bins.iter().enumerate() {
        if v > peak_val {
            peak_val = v;
            peak = i;
        }
    }
    match mode {
        SimccDecodeMode::Argmax => peak as f32 * 0.5,
        SimccDecodeMode::LocalSoftArgmax { radius, tau } => {
            let safe_tau = tau.max(1e-4);
            let lo = peak.saturating_sub(radius);
            let hi = (peak + radius).min(bins.len() - 1);
            let mut max_scaled = f32::NEG_INFINITY;
            for &v in &bins[lo..=hi] {
                let s = v / safe_tau;
                if s > max_scaled {
                    max_scaled = s;
                }
            }
            let mut sum_w = 0.0_f32;
            let mut sum_idx = 0.0_f32;
            for (i, &v) in bins.iter().enumerate().take(hi + 1).skip(lo) {
                let w = ((v / safe_tau) - max_scaled).exp();
                sum_w += w;
                sum_idx += w * i as f32;
            }
            if sum_w > 0.0 {
                (sum_idx / sum_w) * 0.5
            } else {
                peak as f32 * 0.5
            }
        }
    }
}

#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-clamped).exp())
}

fn validate_hand_net_io(session: &Session) -> Result<(), VisionError> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| VisionError::InvalidModelIo {
            model: "hand_net",
            details: "model has no inputs".to_string(),
        })?;
    let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
        return Err(VisionError::InvalidModelIo {
            model: "hand_net",
            details: "input is not a tensor".to_string(),
        });
    };
    if *ty != TensorElementType::Float32 {
        return Err(VisionError::InvalidModelIo {
            model: "hand_net",
            details: format!("expected f32 input, got {ty:?}"),
        });
    }
    let expected_in = [
        1i64,
        3,
        HAND_NET_INPUT_SIZE as i64,
        HAND_NET_INPUT_SIZE as i64,
    ];
    let in_dims: &[i64] = shape;
    if in_dims != expected_in {
        return Err(VisionError::InvalidModelIo {
            model: "hand_net",
            details: format!("expected input {expected_in:?}, got {in_dims:?}"),
        });
    }

    let outputs = session.outputs();
    if outputs.len() != HAND_NET_OUTPUT_SPECS.len() {
        return Err(VisionError::InvalidModelIo {
            model: "hand_net",
            details: format!(
                "expected {} outputs, got {}",
                HAND_NET_OUTPUT_SPECS.len(),
                outputs.len()
            ),
        });
    }
    for (idx, (exp_name, exp_shape)) in HAND_NET_OUTPUT_SPECS.iter().enumerate() {
        let outlet = &outputs[idx];
        if outlet.name() != *exp_name {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: format!(
                    "output[{idx}] expected {exp_name:?}, got {:?}",
                    outlet.name()
                ),
            });
        }
        let ValueType::Tensor {
            ty: oty,
            shape: oshape,
            ..
        } = outlet.dtype()
        else {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: format!("output[{idx}] {exp_name} is not a tensor"),
            });
        };
        if *oty != TensorElementType::Float32 {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: format!("output[{idx}] {exp_name} expected f32, got {oty:?}"),
            });
        }
        let dims: &[i64] = oshape;
        if dims != *exp_shape {
            return Err(VisionError::InvalidModelIo {
                model: "hand_net",
                details: format!("output[{idx}] {exp_name} expected {exp_shape:?}, got {dims:?}"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simcc_decode_argmax_and_soft_argmax_handle_peaks_and_edges() {
        let mut bins = vec![-10.0_f32; HAND_NET_SIMCC_BINS];
        bins[100] = 5.0;
        bins[101] = 5.0;
        let arg = decode_simcc_axis(&bins, SimccDecodeMode::Argmax);
        let soft = decode_simcc_axis(
            &bins,
            SimccDecodeMode::LocalSoftArgmax {
                radius: 3,
                tau: 0.5,
            },
        );
        assert!((arg - 50.0).abs() < 1e-6);
        assert!((soft - 50.25).abs() < 1e-3);

        // Edge clamp check at bin 0.
        let mut edge = vec![-10.0_f32; HAND_NET_SIMCC_BINS];
        edge[0] = 4.0;
        let edge_soft = decode_simcc_axis(
            &edge,
            SimccDecodeMode::LocalSoftArgmax {
                radius: 3,
                tau: 0.5,
            },
        );
        assert!(edge_soft.is_finite() && (0.0..0.01).contains(&edge_soft));
    }

    #[test]
    fn presence_gating_is_never_overridden_by_action_no_hand() {
        let mut raw = HandNetRawOutput {
            presence_logit: 4.0,   // sigmoid ~ 0.982
            handedness_logit: 3.0, // right hand
            action_logits: [-5.0; HAND_NET_NUM_CLASSES],
            ..HandNetRawOutput::default()
        };
        raw.action_logits[9] = 10.0; // action says `no_hand`
        let roi = HandRoi {
            center_x: 320.0,
            center_y: 240.0,
            size: 192.0,
            angle_rad: 0.0,
        };
        let res =
            decode_hand_net_result(&raw, &roi, 640, 480, SimccDecodeMode::Argmax).expect("decode");
        assert!(res.present);
        assert_eq!(res.action_class, 9);
        assert!(res.landmarks.is_right_hand);
    }
}

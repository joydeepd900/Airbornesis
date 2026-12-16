use std::path::Path;

use airbornesis_core::{ComputeConfig, Vec2};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};

use crate::anchors::{NUM_PALM_ANCHORS, PALM_INPUT_SIZE, SsdAnchor, generate_palm_anchors};
use crate::error::VisionError;
use crate::preprocess::{LetterboxParams, PALM_TENSOR_LEN, letterbox_rgb24, unletterbox_point};
use crate::session::{ModelSource, build_session_with_ep, validate_nhwc_f32_input};

const PALM_SCORE_THRESHOLD: f32 = 0.60;
const PALM_NMS_IOU_THRESHOLD: f32 = 0.30;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmDetection {
    pub score: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub keypoints: [Vec2; 7],
}

pub fn decode_palm_candidates(
    regressors: &[f32],
    classificators: &[f32],
    anchors: &[SsdAnchor],
    letterbox: &LetterboxParams,
    score_threshold: f32,
    out: &mut Vec<PalmDetection>,
) -> Result<(), VisionError> {
    out.clear();
    if anchors.len() != NUM_PALM_ANCHORS {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{NUM_PALM_ANCHORS} anchors"),
            actual: format!("{} anchors", anchors.len()),
        });
    }
    if regressors.len() != NUM_PALM_ANCHORS * 18 {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{} floats ([1, 2016, 18])", NUM_PALM_ANCHORS * 18),
            actual: format!("{} floats", regressors.len()),
        });
    }
    if classificators.len() != NUM_PALM_ANCHORS {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{NUM_PALM_ANCHORS} floats ([1, 2016, 1])"),
            actual: format!("{} floats", classificators.len()),
        });
    }

    let input_size = PALM_INPUT_SIZE as f32;
    let inv_scale = 1.0 / letterbox.scale.max(1e-6);

    for (i, anchor) in anchors.iter().enumerate() {
        let logit = classificators[i].clamp(-100.0, 100.0);
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < score_threshold {
            continue;
        }

        let reg = &regressors[i * 18..(i + 1) * 18];
        if !reg.iter().all(|v| v.is_finite()) {
            continue;
        }
        let ax = anchor.cx * input_size;
        let ay = anchor.cy * input_size;

        let center_padded_x = ax + reg[0];
        let center_padded_y = ay + reg[1];
        let center = unletterbox_point(center_padded_x, center_padded_y, letterbox);

        let width = (reg[2].abs() * inv_scale).max(1.0);
        let height = (reg[3].abs() * inv_scale).max(1.0);

        let mut keypoints = [Vec2::ZERO; 7];
        for (j, kp) in keypoints.iter_mut().enumerate() {
            let kx_padded = ax + reg[4 + 2 * j];
            let ky_padded = ay + reg[5 + 2 * j];
            *kp = unletterbox_point(kx_padded, ky_padded, letterbox);
        }

        out.push(PalmDetection {
            score,
            cx: center.x,
            cy: center.y,
            width,
            height,
            keypoints,
        });
    }

    Ok(())
}

#[must_use]
pub fn bbox_iou(a: &PalmDetection, b: &PalmDetection) -> f32 {
    let ax1 = a.cx - 0.5 * a.width;
    let ay1 = a.cy - 0.5 * a.height;
    let ax2 = a.cx + 0.5 * a.width;
    let ay2 = a.cy + 0.5 * a.height;

    let bx1 = b.cx - 0.5 * b.width;
    let by1 = b.cy - 0.5 * b.height;
    let bx2 = b.cx + 0.5 * b.width;
    let by2 = b.cy + 0.5 * b.height;

    let inter_w = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let inter_h = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter_area = inter_w * inter_h;
    if inter_area <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width * a.height).max(1e-6);
    let area_b = (b.width * b.height).max(1e-6);
    inter_area / (area_a + area_b - inter_area).max(1e-6)
}

pub fn nms_palms(candidates: &mut Vec<PalmDetection>, iou_threshold: f32) {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PalmDetection> = Vec::with_capacity(candidates.len());
    for det in candidates.iter().copied() {
        let suppressed = kept.iter().any(|k| bbox_iou(k, &det) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }
    *candidates = kept;
}

#[must_use]
pub fn select_best_palm(
    detections: &[PalmDetection],
    prev_center: Option<Vec2>,
) -> Option<&PalmDetection> {
    let first = detections.first()?;
    let Some(prev) = prev_center else {
        return Some(first);
    };

    // Prefer the palm closest to the previous tracked palm among competitive detections
    // so background faces or second hands don't steal focus.
    detections
        .iter()
        .filter(|d| d.score >= (first.score - 0.15).max(PALM_SCORE_THRESHOLD))
        .min_by(|a, b| {
            let da = Vec2::new(a.cx, a.cy).distance(prev);
            let db = Vec2::new(b.cx, b.cy).distance(prev);
            da.total_cmp(&db)
        })
        .or(Some(first))
}

pub struct PalmDetector {
    session: Session,
    active_provider: String,
    anchors: Vec<SsdAnchor>,
    input_buf: Vec<f32>,
    candidates: Vec<PalmDetection>,
    reg_out_idx: usize,
    cls_out_idx: usize,
}

impl PalmDetector {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        config: &ComputeConfig,
    ) -> Result<Self, VisionError> {
        Self::load_from_source(env, ModelSource::File(model_path), config)
    }

    pub(crate) fn load_from_source(
        env: &Environment,
        source: ModelSource<'_>,
        config: &ComputeConfig,
    ) -> Result<Self, VisionError> {
        let (session, active_provider) = build_session_with_ep(env, source, config)?;
        validate_nhwc_f32_input(&session, "palm_detector", PALM_INPUT_SIZE as i64)?;
        let (reg_out_idx, cls_out_idx) = resolve_palm_outputs(&session)?;

        Ok(Self {
            session,
            active_provider,
            anchors: generate_palm_anchors(),
            input_buf: vec![0.0; PALM_TENSOR_LEN],
            candidates: Vec::with_capacity(32),
            reg_out_idx,
            cls_out_idx,
        })
    }

    #[must_use]
    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    pub fn detect(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prev_center: Option<Vec2>,
    ) -> Result<Option<PalmDetection>, VisionError> {
        let letterbox = letterbox_rgb24(rgb, width, height, &mut self.input_buf)?;
        let input_tensor = TensorRef::from_array_view((
            [1usize, PALM_INPUT_SIZE, PALM_INPUT_SIZE, 3],
            self.input_buf.as_slice(),
        ))?;

        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (_, reg_data) = outputs[self.reg_out_idx].try_extract_tensor::<f32>()?;
        let (_, cls_data) = outputs[self.cls_out_idx].try_extract_tensor::<f32>()?;

        decode_palm_candidates(
            reg_data,
            cls_data,
            &self.anchors,
            &letterbox,
            PALM_SCORE_THRESHOLD,
            &mut self.candidates,
        )?;
        nms_palms(&mut self.candidates, PALM_NMS_IOU_THRESHOLD);
        Ok(select_best_palm(&self.candidates, prev_center).copied())
    }
}

fn resolve_palm_outputs(session: &Session) -> Result<(usize, usize), VisionError> {
    let outputs = session.outputs();
    let mut reg_idx = None;
    let mut cls_idx = None;

    for (idx, outlet) in outputs.iter().enumerate() {
        let ValueType::Tensor { shape, .. } = outlet.dtype() else {
            continue;
        };
        let dims: &[i64] = shape;
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 18 || outlet.name().to_ascii_lowercase().contains("regress") {
            reg_idx = Some(idx);
        } else if last_dim == 1 || outlet.name().to_ascii_lowercase().contains("classif") {
            cls_idx = Some(idx);
        }
    }

    match (reg_idx, cls_idx) {
        (Some(r), Some(c)) if r != c => Ok((r, c)),
        _ => Err(VisionError::InvalidModelIo {
            model: "palm_detector",
            details: format!(
                "could not resolve [1, 2016, 18] regressors and [1, 2016, 1] classificators outputs from {} outlets",
                outputs.len()
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_and_nms_suppresses_overlapping_lower_score_box() {
        let anchors = generate_palm_anchors();
        let mut reg = vec![0.0f32; NUM_PALM_ANCHORS * 18];
        let mut cls = vec![-20.0f32; NUM_PALM_ANCHORS];

        // Candidate 10: high logit -> score > 0.9
        cls[10] = 3.0;
        reg[10 * 18 + 2] = 60.0;
        reg[10 * 18 + 3] = 60.0;

        // Candidate 11: nearby anchor with lower score -> should be suppressed by IoU NMS.
        cls[11] = 1.5;
        reg[11 * 18 + 2] = 60.0;
        reg[11 * 18 + 3] = 60.0;

        // Candidate 1800: distant anchor -> survives NMS.
        cls[1800] = 2.0;
        reg[1800 * 18 + 2] = 50.0;
        reg[1800 * 18 + 3] = 50.0;

        let lb = LetterboxParams {
            scale: 192.0 / 640.0,
            pad_x: 0.0,
            pad_y: 24.0,
            src_width: 640,
            src_height: 480,
        };
        let mut dets = Vec::new();
        decode_palm_candidates(&reg, &cls, &anchors, &lb, 0.60, &mut dets).expect("decode");
        assert_eq!(dets.len(), 3);

        nms_palms(&mut dets, 0.30);
        assert_eq!(dets.len(), 2);
        assert!(dets[0].score > dets[1].score);

        // Closest to previous palm center is preferred when scores are competitive.
        let second = dets[1];
        let picked = select_best_palm(&dets, Some(Vec2::new(second.cx, second.cy)))
            .expect("select best palm");
        assert!((picked.cx - second.cx).abs() < 1e-4);
    }
}

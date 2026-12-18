use std::path::Path;

use airbornesis_core::{ComputeConfig, HandLandmarks, Vec3};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};

use crate::error::VisionError;
use crate::preprocess::{HAND_INPUT_SIZE, HAND_TENSOR_LEN, HandRoi, warp_roi_rgb24};
use crate::session::{ModelSource, build_session_with_ep, validate_nhwc_f32_input};

pub fn decode_hand_landmarks(
    landmarks_screen: &[f32],
    confidence: f32,
    handedness: f32,
    roi: &HandRoi,
    img_width: u32,
    img_height: u32,
    mirror_horizontal: bool,
) -> Result<HandLandmarks, VisionError> {
    decode_hand_landmarks_with_world(
        landmarks_screen,
        None,
        confidence,
        handedness,
        roi,
        img_width,
        img_height,
        mirror_horizontal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_hand_landmarks_with_world(
    landmarks_screen: &[f32],
    landmarks_world: Option<&[f32]>,
    confidence: f32,
    handedness: f32,
    roi: &HandRoi,
    img_width: u32,
    img_height: u32,
    mirror_horizontal: bool,
) -> Result<HandLandmarks, VisionError> {
    if landmarks_screen.len() < 63 {
        return Err(VisionError::ShapeMismatch {
            expected: "at least 63 floats ([1, 63])".to_string(),
            actual: format!("{} floats", landmarks_screen.len()),
        });
    }
    if img_width == 0 || img_height == 0 {
        return Err(VisionError::InvalidFrame(
            "image dimensions must be non-zero".to_string(),
        ));
    }

    let inv_w = 1.0 / img_width as f32;
    let inv_h = 1.0 / img_height as f32;
    let inv_crop = 1.0 / HAND_INPUT_SIZE as f32;

    let mut points = [Vec3::ZERO; 21];
    for (i, point) in points.iter_mut().enumerate() {
        let u = landmarks_screen[i * 3];
        let v = landmarks_screen[i * 3 + 1];
        let z = landmarks_screen[i * 3 + 2];

        let projected = roi.unproject_pixel(u, v);
        let mut nx = projected.x * inv_w;
        let ny = projected.y * inv_h;
        let nz = z * inv_crop;

        if mirror_horizontal {
            nx = 1.0 - nx;
        }
        *point = Vec3::new(nx, ny, nz);
    }

    let world_points = if let Some(raw_world) = landmarks_world {
        if raw_world.len() < 63 {
            return Err(VisionError::ShapeMismatch {
                expected: "at least 63 world floats ([1, 63])".to_string(),
                actual: format!("{} floats", raw_world.len()),
            });
        }
        let mut wp = [Vec3::ZERO; 21];
        for (i, point) in wp.iter_mut().enumerate() {
            let mut wx = raw_world[i * 3];
            let wy = raw_world[i * 3 + 1];
            let wz = raw_world[i * 3 + 2];
            if mirror_horizontal {
                wx = -wx;
            }
            *point = Vec3::new(wx, wy, wz);
        }
        Some(wp)
    } else {
        None
    };

    let is_right_hand = if mirror_horizontal {
        handedness < 0.5
    } else {
        handedness >= 0.5
    };

    Ok(HandLandmarks {
        points,
        world_points,
        confidence,
        is_right_hand,
    })
}

fn select_screen_and_world_slices<'a>(
    first: &'a [f32],
    second: Option<&'a [f32]>,
) -> (&'a [f32], Option<&'a [f32]>) {
    let max_abs_first = first.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    let Some(second) = second else {
        return (first, None);
    };
    let max_abs_second = second.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if max_abs_first < 2.0 && max_abs_second > 5.0 {
        (second, Some(first))
    } else if max_abs_second < 2.0 && max_abs_first > 5.0 {
        (first, Some(second))
    } else if max_abs_first < 2.0 {
        (first, None)
    } else {
        (first, (max_abs_second < 2.0).then_some(second))
    }
}

pub struct HandLandmarkEstimator {
    session: Session,
    active_provider: String,
    input_buf: Vec<f32>,
    screen_indices: [Option<usize>; 2],
    conf_idx: usize,
    handedness_idx: usize,
}

impl HandLandmarkEstimator {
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
        validate_nhwc_f32_input(&session, "hand_landmark", HAND_INPUT_SIZE as i64)?;
        let (screen_indices, conf_idx, handedness_idx) = resolve_hand_outputs(&session)?;

        Ok(Self {
            session,
            active_provider,
            input_buf: vec![0.0; HAND_TENSOR_LEN],
            screen_indices,
            conf_idx,
            handedness_idx,
        })
    }

    #[must_use]
    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    /// Runs landmark inference on `roi` and returns unmirrored camera-space landmarks.
    /// Mirroring for selfie mode is applied by `VisionPipeline` after updating the next-frame ROI.
    pub fn estimate_unmirrored(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        roi: &HandRoi,
    ) -> Result<HandLandmarks, VisionError> {
        warp_roi_rgb24(rgb, width, height, roi, &mut self.input_buf)?;
        let input_tensor = TensorRef::from_array_view((
            [1usize, HAND_INPUT_SIZE, HAND_INPUT_SIZE, 3],
            self.input_buf.as_slice(),
        ))?;

        let outputs = self.session.run(ort::inputs![input_tensor])?;

        let primary_idx = self.screen_indices[0].ok_or_else(|| VisionError::InvalidModelIo {
            model: "hand_landmark",
            details: "missing 63-element landmark output".to_string(),
        })?;
        let (_, first_lm) = outputs[primary_idx].try_extract_tensor::<f32>()?;
        let second_lm = if let Some(alt_idx) = self.screen_indices[1] {
            let (_, alt) = outputs[alt_idx].try_extract_tensor::<f32>()?;
            Some(alt)
        } else {
            None
        };
        let (screen_lm, world_lm) = select_screen_and_world_slices(first_lm, second_lm);

        let (_, conf_data) = outputs[self.conf_idx].try_extract_tensor::<f32>()?;
        let (_, hand_data) = outputs[self.handedness_idx].try_extract_tensor::<f32>()?;

        let confidence = conf_data.first().copied().unwrap_or(0.0);
        let handedness = hand_data.first().copied().unwrap_or(0.5);

        decode_hand_landmarks_with_world(
            screen_lm, world_lm, confidence, handedness, roi, width, height, false,
        )
    }
}

fn resolve_hand_outputs(
    session: &Session,
) -> Result<([Option<usize>; 2], usize, usize), VisionError> {
    let outputs = session.outputs();
    let mut lm_candidates: Vec<(usize, String)> = Vec::new();
    let mut scalar_candidates: Vec<(usize, String)> = Vec::new();

    for (idx, outlet) in outputs.iter().enumerate() {
        let ValueType::Tensor { shape, .. } = outlet.dtype() else {
            continue;
        };
        let dims: &[i64] = shape;
        let prod: i64 = dims.iter().map(|&d| if d <= 0 { 1 } else { d }).product();
        let name = outlet.name().to_ascii_lowercase();

        if prod == 63 {
            lm_candidates.push((idx, name));
        } else if prod == 1 {
            scalar_candidates.push((idx, name));
        }
    }

    if lm_candidates.is_empty() || scalar_candidates.len() < 2 {
        return Err(VisionError::InvalidModelIo {
            model: "hand_landmark",
            details: format!(
                "expected 63-float landmark tensor(s) and 2 scalar outputs, found {} lm and {} scalar in {} outlets",
                lm_candidates.len(),
                scalar_candidates.len(),
                outputs.len()
            ),
        });
    }

    // Prefer explicit "screen" name and avoid "world" when ordering the two 63-float tensors.
    lm_candidates.sort_by_key(|(idx, name)| {
        if name.contains("screen") {
            (0usize, *idx)
        } else if name.contains("world") {
            (2usize, *idx)
        } else {
            (1usize, *idx)
        }
    });

    let screen_indices = [
        Some(lm_candidates[0].0),
        lm_candidates.get(1).map(|(i, _)| *i),
    ];

    let conf_idx = scalar_candidates
        .iter()
        .find(|(_, name)| name.contains("conf") || name.contains("score"))
        .map(|(i, _)| *i)
        .unwrap_or(scalar_candidates[0].0);

    let handedness_idx = scalar_candidates
        .iter()
        .find(|(i, name)| *i != conf_idx && name.contains("hand"))
        .or_else(|| scalar_candidates.iter().find(|(i, _)| *i != conf_idx))
        .map(|(i, _)| *i)
        .unwrap_or(scalar_candidates[1].0);

    Ok((screen_indices, conf_idx, handedness_idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_projects_crop_center_and_applies_selfie_mirror() {
        let mut raw = vec![0.0f32; 63];
        // Landmark 0 at exact crop center (112, 112, 0).
        raw[0] = 112.0;
        raw[1] = 112.0;
        raw[2] = 0.0;
        // Landmark 9 at (112, 56, -11.2).
        raw[9 * 3] = 112.0;
        raw[9 * 3 + 1] = 56.0;
        raw[9 * 3 + 2] = -11.2;

        let roi = HandRoi {
            center_x: 160.0, // 0.25 * 640
            center_y: 240.0, // 0.50 * 480
            size: 200.0,
            angle_rad: 0.0,
        };

        let unmirrored = decode_hand_landmarks(&raw, 0.92, 0.85, &roi, 640, 480, false)
            .expect("decode unmirrored");
        assert!((unmirrored.points[0].x - 0.25).abs() < 1e-5);
        assert!((unmirrored.points[0].y - 0.50).abs() < 1e-5);
        assert!(unmirrored.is_right_hand);

        let mirrored =
            decode_hand_landmarks(&raw, 0.92, 0.85, &roi, 640, 480, true).expect("decode mirrored");
        assert!((mirrored.points[0].x - 0.75).abs() < 1e-5);
        assert!((mirrored.points[0].y - 0.50).abs() < 1e-5);
        assert!(!mirrored.is_right_hand);
    }

    #[test]
    fn decode_preserves_optional_world_landmarks_and_selects_screen_and_world() {
        let mut screen = vec![0.0f32; 63];
        screen[0] = 112.0;
        screen[1] = 112.0;
        screen[4 * 3] = 90.0;
        screen[4 * 3 + 1] = 100.0;

        let mut world = vec![0.0f32; 63];
        world[4 * 3] = 0.025;
        world[4 * 3 + 1] = -0.04;
        world[4 * 3 + 2] = -0.015;

        let roi = HandRoi {
            center_x: 320.0,
            center_y: 240.0,
            size: 200.0,
            angle_rad: 0.0,
        };

        let mirrored = decode_hand_landmarks_with_world(
            &screen,
            Some(&world),
            0.94,
            0.85,
            &roi,
            640,
            480,
            true,
        )
        .expect("decode with world");
        let wp = mirrored.world_points.expect("world_points decoded");
        assert!((wp[4].x + 0.025).abs() < 1e-6);
        assert!((wp[4].y + 0.04).abs() < 1e-6);
        assert!((wp[4].z + 0.015).abs() < 1e-6);

        let (picked_s, picked_w) = select_screen_and_world_slices(&world, Some(&screen));
        assert!(picked_s[0] > 50.0);
        assert!(picked_w.is_some());
    }
}

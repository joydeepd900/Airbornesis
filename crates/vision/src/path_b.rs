//! Dev-only Path B (`[1, 3, 192, 192]` NCHW RGB `[0.0, 1.0]`) ONNX runner.
//!
//! Strictly gated behind `--features dev-capture`. Never used in release runtime.

use std::path::Path;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef, ValueType};

use crate::error::VisionError;

pub const ACTION_INPUT_SIZE: usize = 192;
pub const ACTION_TENSOR_LEN: usize = 3 * ACTION_INPUT_SIZE * ACTION_INPUT_SIZE;
pub const PATH_B_NUM_CLASSES: usize = 10;

/// Exact ordered class names shared with `airbornesis-ml/src/constants.py`.
pub const PATH_B_CLASS_NAMES: [&str; PATH_B_NUM_CLASSES] = [
    "open_palm",
    "fist",
    "left_pinch",
    "right_pinch",
    "middle_pinch",
    "scroll",
    "zoom",
    "pinky_swipe",
    "index_swipe",
    "no_hand",
];

/// Creates an explicit `ort::environment::Environment` for dev-only Path B runners.
pub fn create_ort_env(name: &str) -> Result<Environment, VisionError> {
    Ok(ort::init().with_name(name).build()?)
}

/// CPU-EP runner for a static `[1, 3, 192, 192]` -> `[1, 10]` Path B ONNX model.
pub struct PathBActionSession {
    session: Session,
}

impl PathBActionSession {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<Self, VisionError> {
        if !model_path.is_file() {
            return Err(VisionError::InvalidFrame(format!(
                "Path B ONNX model not found at '{}'",
                model_path.display()
            )));
        }

        let threads = intra_threads.clamp(1, 16);
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?
            .commit_from_file(model_path)?;

        validate_nchw_f32_io(&session)?;
        Ok(Self { session })
    }

    pub fn run_nchw(&mut self, input: &[f32]) -> Result<[f32; PATH_B_NUM_CLASSES], VisionError> {
        if input.len() != ACTION_TENSOR_LEN {
            return Err(VisionError::ShapeMismatch {
                expected: format!("{ACTION_TENSOR_LEN} floats ([1, 3, 192, 192] NCHW)"),
                actual: format!("{} floats", input.len()),
            });
        }

        let input_tensor = TensorRef::from_array_view((
            [1usize, 3usize, ACTION_INPUT_SIZE, ACTION_INPUT_SIZE],
            input,
        ))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (_, logits) = outputs[0].try_extract_tensor::<f32>()?;
        if logits.len() < PATH_B_NUM_CLASSES {
            return Err(VisionError::ShapeMismatch {
                expected: format!("{PATH_B_NUM_CLASSES} floats ([1, 10])"),
                actual: format!("{} floats", logits.len()),
            });
        }

        let mut out = [0.0_f32; PATH_B_NUM_CLASSES];
        out.copy_from_slice(&logits[..PATH_B_NUM_CLASSES]);
        Ok(out)
    }
}

fn validate_nchw_f32_io(session: &Session) -> Result<(), VisionError> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| VisionError::InvalidModelIo {
            model: "path_b_action",
            details: "model has no inputs".to_string(),
        })?;
    let ValueType::Tensor {
        ty,
        shape,
        dimension_symbols: _,
    } = input.dtype()
    else {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: "input is not a tensor".to_string(),
        });
    };
    if *ty != TensorElementType::Float32 {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: format!("expected f32 input tensor, got {ty:?}"),
        });
    }
    let dims: &[i64] = shape;
    let expected = [1i64, 3, ACTION_INPUT_SIZE as i64, ACTION_INPUT_SIZE as i64];
    if dims != expected {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: format!("expected input shape {expected:?}, got {dims:?}"),
        });
    }

    let output = session
        .outputs()
        .first()
        .ok_or_else(|| VisionError::InvalidModelIo {
            model: "path_b_action",
            details: "model has no outputs".to_string(),
        })?;
    let ValueType::Tensor {
        ty: out_ty,
        shape: out_shape,
        ..
    } = output.dtype()
    else {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: "output is not a tensor".to_string(),
        });
    };
    if *out_ty != TensorElementType::Float32 {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: format!("expected f32 output tensor, got {out_ty:?}"),
        });
    }
    let out_dims: &[i64] = out_shape;
    let out_prod: i64 = out_dims
        .iter()
        .map(|&d| if d <= 0 { 1 } else { d })
        .product();
    if out_prod != PATH_B_NUM_CLASSES as i64 {
        return Err(VisionError::InvalidModelIo {
            model: "path_b_action",
            details: format!("expected {PATH_B_NUM_CLASSES} output logits, got {out_dims:?}"),
        });
    }
    Ok(())
}

/// Computes numerically stable softmax top-1 `(class_idx, probability)`.
#[must_use]
pub fn softmax_top1(logits: &[f32; PATH_B_NUM_CLASSES]) -> (usize, f32) {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    let mut best_idx = 0usize;
    let mut best_exp = 0.0_f32;
    for (idx, &val) in logits.iter().enumerate() {
        let e = (val - max_val).exp();
        sum_exp += e;
        if e > best_exp {
            best_exp = e;
            best_idx = idx;
        }
    }
    let prob = if sum_exp > 0.0 {
        best_exp / sum_exp
    } else {
        0.0
    };
    (best_idx, prob)
}

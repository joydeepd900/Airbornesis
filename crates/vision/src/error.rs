use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error(
        "ONNX models not found (expected palm detector at '{palm_path}' and hand pose model at '{handpose_path}'). \
Download them with `powershell -ExecutionPolicy Bypass -File assets/models/download_models.ps1` (Windows) \
or `bash assets/models/download_models.sh` (Linux/macOS)."
    )]
    ModelsMissing {
        palm_path: PathBuf,
        handpose_path: PathBuf,
    },

    #[error(
        "Airbornesis-HandNet model not found at '{model_path}'. \
Place `hand_net_int8.onnx` in your models directory or switch `[compute] landmark_backend = \"mediapipe\"` in config.toml."
    )]
    HandNetModelMissing { model_path: PathBuf },

    #[error("ONNX model '{model}' has incompatible I/O signature: {details}")]
    InvalidModelIo {
        model: &'static str,
        details: String,
    },

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("invalid input frame: {0}")]
    InvalidFrame(String),

    #[error("tensor shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch { expected: String, actual: String },
}

impl<R> From<ort::Error<R>> for VisionError {
    fn from(err: ort::Error<R>) -> Self {
        Self::Ort(err.to_string())
    }
}

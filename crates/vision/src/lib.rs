#![forbid(unsafe_code)]

//! ONNX Runtime vision pipeline for two-stage MediaPipe palm detection and
//! 21-landmark hand pose estimation.

pub mod anchors;
pub mod error;
pub mod landmarks;
pub mod palm;
pub mod pipeline;
pub mod preprocess;
pub mod session;

pub use anchors::{NUM_PALM_ANCHORS, PALM_INPUT_SIZE, SsdAnchor, generate_palm_anchors};
pub use error::VisionError;
pub use landmarks::{
    HandLandmarkEstimator, decode_hand_landmarks, decode_hand_landmarks_with_world,
};
pub use palm::{
    PalmDetection, PalmDetector, PalmSelectOptions, bbox_iou, decode_palm_candidates, nms_palms,
    select_best_palm, select_best_palm_filtered,
};
pub use pipeline::{TrackingMode, VisionOutput, VisionPipeline, VisionTimings};
pub use preprocess::{
    HAND_INPUT_SIZE, HAND_TENSOR_LEN, HandRoi, LetterboxParams, PALM_TENSOR_LEN,
    compute_hand_angle, compute_palm_basis_angle, letterbox_rgb24, unletterbox_point,
    warp_roi_rgb24, wrap_angle_pi,
};
pub use session::available_providers;

pub fn crate_name() -> &'static str {
    "airbornesis-vision"
}

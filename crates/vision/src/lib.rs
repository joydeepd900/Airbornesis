#![forbid(unsafe_code)]

//! ONNX Runtime vision pipeline for two-stage MediaPipe palm detection and
//! 21-landmark hand pose estimation.

pub mod anchors;
pub mod error;
pub mod hand_net;
pub mod landmarks;
pub mod palm;
#[cfg(feature = "dev-capture")]
pub mod path_b;
pub mod pipeline;
pub mod preprocess;
pub mod session;

pub use anchors::{NUM_PALM_ANCHORS, PALM_INPUT_SIZE, SsdAnchor, generate_palm_anchors};
pub use error::VisionError;
pub use hand_net::{
    HAND_NET_INPUT_SIZE, HAND_NET_NUM_CLASSES, HAND_NET_NUM_KEYPOINTS, HAND_NET_PRESENCE_THRESHOLD,
    HAND_NET_SIMCC_BINS, HAND_NET_SIMCC_LEN, HAND_NET_SOFT_ARGMAX_RADIUS, HAND_NET_SOFT_ARGMAX_TAU,
    HAND_NET_TENSOR_LEN, HandNetRawOutput, HandNetResult, HandNetSession, SimccDecodeMode,
    decode_hand_net_result, decode_simcc_2d, decode_simcc_axis, sigmoid, softmax_probs,
};
pub use landmarks::{
    HandLandmarkEstimator, decode_hand_landmarks, decode_hand_landmarks_with_world,
};
pub use palm::{
    PalmDetection, PalmDetector, PalmSelectOptions, bbox_iou, decode_palm_candidates, nms_palms,
    select_best_palm, select_best_palm_filtered,
};
#[cfg(feature = "dev-capture")]
pub use path_b::{
    ACTION_INPUT_SIZE, ACTION_TENSOR_LEN, PATH_B_CLASS_NAMES, PATH_B_NUM_CLASSES,
    PathBActionSession, create_ort_env, softmax_top1,
};
pub use pipeline::{
    HAND_NET_MODEL_NAME, HANDPOSE_MODEL_NAME, PALM_MODEL_NAME, TrackingMode, VisionEnvironment,
    VisionOutput, VisionPipeline, VisionTimings,
};
#[cfg(feature = "dev-capture")]
pub use preprocess::warp_roi_rgb24_u8;
pub use preprocess::{
    HAND_INPUT_SIZE, HAND_TENSOR_LEN, HandRoi, LetterboxParams, PALM_TENSOR_LEN,
    compute_hand_angle, compute_palm_basis_angle, letterbox_rgb24, unletterbox_point,
    warp_roi_rgb24, warp_roi_rgb24_nchw_f32, wrap_angle_pi,
};
pub use session::available_providers;

pub fn crate_name() -> &'static str {
    "airbornesis-vision"
}

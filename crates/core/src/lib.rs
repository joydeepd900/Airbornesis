#![forbid(unsafe_code)]

//! Pure-Rust domain math, signal processing, configuration, and gesture FSM
//! for Airbornesis. Zero OS, camera, or ONNX dependencies.

pub mod actions;
pub mod ballistics;
pub mod bridge;
pub mod config;
pub mod filter;
pub mod gesture_fsm;
pub mod landmarks;
pub mod math;
pub mod personal_click;
pub mod pipeline;
pub mod ring_buffer;

pub use actions::{
    ActionBatch, ActionEvent, GestureState, MouseButton, SystemShortcut, VirtualKey,
};
pub use ballistics::{ActiveZoneMapper, TouchpadBallistics, TouchpadBallisticsParams};
pub use bridge::{
    ActionLogEntry, CameraDescriptor, ControlCommand, LatencySample, PreviewFrame, RuntimeBridge,
    RuntimeStatus, TelemetrySnapshot, TouchpadSwipeSyncStatus, UinputStatus,
};
pub use config::{
    AppConfig, CURRENT_CONFIG_VERSION, CameraConfig, ComputeConfig, ComputeProvider, ConfigError,
    GeneralConfig, GesturesConfig, LandmarkBackend, LinuxWorkspaceShortcut, PointerConfig,
    PointerMode, SwipeHorizontalAction, SwipeVerticalAction,
};
pub use filter::{
    DwellPointerFilter, LandmarkOneEuroFilter, OneEuroFilter2D, OneEuroParams, PointerFilter,
    ScalarOneEuroFilter,
};
pub use gesture_fsm::{
    ACTION_HEAD_NUM_CLASSES, ActionHint, GestureStateMachine, PINKY_SWIPE_BOX_RADIUS,
    PINKY_VOLUME_ENGAGE_RADIUS, PINKY_VOLUME_STEP_DIST, SWIPE_BOX_RADIUS,
};
pub use landmarks::{Finger, FingerCurlTracker, FingerPosture, HandLandmarks, PinchRatios};
pub use math::{Vec2, Vec3, clamp_finite, smoothstep};
pub use personal_click::{
    CalibrationFitError, CalibrationFitSummary, MIN_CALIBRATION_SAMPLES_PER_CLASS,
    PERSONAL_FEATURE_DIM, PersonalClickProfile, extract_click_features, fit_personal_click_profile,
    fit_personal_click_profile_for_backend,
};
pub use pipeline::CorePipeline;
pub use ring_buffer::{MoveSample, RingBuffer};

pub fn crate_name() -> &'static str {
    "airbornesis-core"
}

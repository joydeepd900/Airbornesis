use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use airbornesis_core::{ActionHint, AppConfig, HandLandmarks, LandmarkBackend, Vec2, Vec3};
use ort::environment::Environment;

use crate::error::VisionError;
use crate::hand_net::{HandNetSession, SimccDecodeMode};
use crate::landmarks::HandLandmarkEstimator;
use crate::palm::{PalmDetection, PalmDetector, PalmSelectOptions};
use crate::preprocess::HandRoi;
use crate::session::ModelSource;

pub const PALM_MODEL_NAME: &str = "palm_detection_mediapipe_2023feb.onnx";
pub const HANDPOSE_MODEL_NAME: &str = "handpose_estimation_mediapipe_2023feb.onnx";
pub const HAND_NET_MODEL_NAME: &str = "hand_net_int8.onnx";

#[cfg(feature = "embed-models")]
const EMBEDDED_PALM_ONNX: &[u8] =
    include_bytes!("../../../assets/models/palm_detection_mediapipe_2023feb.onnx");
#[cfg(feature = "embed-models")]
const EMBEDDED_HANDPOSE_ONNX: &[u8] =
    include_bytes!("../../../assets/models/handpose_estimation_mediapipe_2023feb.onnx");
#[cfg(feature = "embed-handnet")]
const EMBEDDED_HAND_NET_ONNX: &[u8] = include_bytes!("../../../assets/models/hand_net_int8.onnx");

const HAND_CONFIDENCE_THRESHOLD: f32 = 0.50;
/// HandNet was trained on `2.6x` palm ROIs (measured hand-normalized optimum: `2.26x–2.60x`).
/// Using `2.35x` for HandNet tracking prevents tight wrist clipping on curled fists/swipes at distance.
const HAND_NET_TRACKING_ROI_SCALE: f32 = 2.35;
const TRACKING_LOSS_FRAMES: u32 = 3;
const PALM_MEMORY_TTL: Duration = Duration::from_secs(4);
const CROWD_MIN_FOREGROUND_NORM: f32 = 0.055;
const CROWD_LOCK_HOLD: Duration = Duration::from_millis(500);
const CROWD_LOCK_SCALE_RATIO: f32 = 0.55;
const CROWD_LOCK_MAX_FLOOR_NORM: f32 = 0.11;
const CROWD_LOCK_EXPIRY: Duration = Duration::from_secs(15);
const SLOT_SWAP_RECOVERY_COOLDOWN: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackingMode {
    #[default]
    Searching,
    Tracking,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VisionTimings {
    pub mode: TrackingMode,
    pub palm_ms: f32,
    pub landmark_ms: f32,
    pub total_ms: f32,
    pub throttled_idle: bool,
}

#[derive(Debug, Clone)]
pub struct VisionOutput {
    pub landmarks: Option<HandLandmarks>,
    pub action_hint: Option<ActionHint>,
    pub roi: Option<HandRoi>,
    pub timings: VisionTimings,
}

enum Stage2Estimator {
    MediaPipe(HandLandmarkEstimator),
    HandNet(HandNetSession),
}

impl Stage2Estimator {
    fn active_provider(&self) -> &str {
        match self {
            Self::MediaPipe(est) => est.active_provider(),
            Self::HandNet(net) => net.active_provider(),
        }
    }

    fn estimate_unmirrored(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        roi: &HandRoi,
    ) -> Result<(HandLandmarks, Option<ActionHint>), VisionError> {
        match self {
            Self::MediaPipe(est) => Ok((est.estimate_unmirrored(rgb, width, height, roi)?, None)),
            Self::HandNet(net) => {
                let res =
                    net.estimate_unmirrored(rgb, width, height, roi, SimccDecodeMode::default())?;
                Ok((
                    res.landmarks,
                    Some(ActionHint {
                        probs: res.action_probs,
                    }),
                ))
            }
        }
    }
}

/// Opaque handle to an ONNX Runtime environment owned by the vision pipeline caller.
/// Keeping this handle alive prevents `ort 2.0.0-rc.15`'s internal `OnceLock<Weak<_>>`
/// from becoming permanently poisoned after a failed model load.
#[derive(Clone)]
pub struct VisionEnvironment(Environment);

impl VisionEnvironment {
    pub fn init() -> Result<Self, VisionError> {
        Ok(Self(ort::init().with_name("airbornesis").build()?))
    }
}

pub struct VisionPipeline {
    _env: Environment,
    palm: PalmDetector,
    stage2: Stage2Estimator,
    active_backend: LandmarkBackend,
    mode: TrackingMode,
    prev_roi: Option<HandRoi>,
    prev_unmirrored_lm: Option<[Vec3; 21]>,
    last_slot_recovery_at: Option<Instant>,
    tracker: PalmAcquisitionTracker,
    low_conf_streak: u32,
    idle_since: Instant,
    last_search_at: Option<Instant>,
    active_provider_name: String,
}

impl VisionPipeline {
    /// Checks that all required ONNX files for the selected backend exist (or are embedded)
    /// before initializing ONNX Runtime or loading Stage 1.
    pub fn validate_dir_models_exist(
        models_dir: &Path,
        config: &AppConfig,
    ) -> Result<(), VisionError> {
        let palm_path = models_dir.join(PALM_MODEL_NAME);
        let handpose_path = models_dir.join(HANDPOSE_MODEL_NAME);
        let embedded = cfg!(feature = "embed-models");

        if !palm_path.is_file() && !embedded {
            return Err(VisionError::ModelsMissing {
                palm_path,
                handpose_path,
            });
        }

        match config.compute.landmark_backend {
            LandmarkBackend::MediaPipe => {
                if !handpose_path.is_file() && !embedded {
                    return Err(VisionError::ModelsMissing {
                        palm_path,
                        handpose_path,
                    });
                }
            }
            LandmarkBackend::HandNet => {
                let hand_net_path = models_dir.join(HAND_NET_MODEL_NAME);
                if !hand_net_path.is_file() && !cfg!(feature = "embed-handnet") {
                    return Err(VisionError::HandNetModelMissing {
                        model_path: hand_net_path,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn load_from_dir(models_dir: &Path, config: &AppConfig) -> Result<Self, VisionError> {
        Self::validate_dir_models_exist(models_dir, config)?;
        let env = VisionEnvironment::init()?;
        Self::load_from_dir_with_env(&env, models_dir, config)
    }

    pub fn load_from_dir_with_env(
        env: &VisionEnvironment,
        models_dir: &Path,
        config: &AppConfig,
    ) -> Result<Self, VisionError> {
        Self::validate_dir_models_exist(models_dir, config)?;
        let (palm, stage2) = Self::build_models_from_dir(&env.0, models_dir, config)?;
        let active_provider_name = stage2.active_provider().to_string();

        Ok(Self {
            _env: env.0.clone(),
            palm,
            stage2,
            active_backend: config.compute.landmark_backend,
            mode: TrackingMode::Searching,
            prev_roi: None,
            prev_unmirrored_lm: None,
            last_slot_recovery_at: None,
            tracker: PalmAcquisitionTracker::default(),
            low_conf_streak: 0,
            idle_since: Instant::now(),
            last_search_at: None,
            active_provider_name,
        })
    }

    pub fn reload_from_dir(
        &mut self,
        models_dir: &Path,
        config: &AppConfig,
    ) -> Result<(), VisionError> {
        Self::validate_dir_models_exist(models_dir, config)?;
        let (palm, stage2) = Self::build_models_from_dir(&self._env, models_dir, config)?;
        self.active_provider_name = stage2.active_provider().to_string();
        self.palm = palm;
        self.stage2 = stage2;
        self.active_backend = config.compute.landmark_backend;
        self.reset_tracking();
        Ok(())
    }

    fn build_models_from_dir(
        env: &Environment,
        models_dir: &Path,
        config: &AppConfig,
    ) -> Result<(PalmDetector, Stage2Estimator), VisionError> {
        let palm_path = models_dir.join(PALM_MODEL_NAME);
        let handpose_path = models_dir.join(HANDPOSE_MODEL_NAME);
        let palm = if palm_path.is_file() {
            PalmDetector::load_from_source(env, ModelSource::File(&palm_path), &config.compute)?
        } else {
            #[cfg(feature = "embed-models")]
            {
                PalmDetector::load_from_source(
                    env,
                    ModelSource::Memory(EMBEDDED_PALM_ONNX),
                    &config.compute,
                )?
            }
            #[cfg(not(feature = "embed-models"))]
            {
                return Err(VisionError::ModelsMissing {
                    palm_path,
                    handpose_path,
                });
            }
        };

        let stage2 = match config.compute.landmark_backend {
            LandmarkBackend::MediaPipe => {
                if handpose_path.is_file() {
                    Stage2Estimator::MediaPipe(HandLandmarkEstimator::load_from_source(
                        env,
                        ModelSource::File(&handpose_path),
                        &config.compute,
                    )?)
                } else {
                    #[cfg(feature = "embed-models")]
                    {
                        Stage2Estimator::MediaPipe(HandLandmarkEstimator::load_from_source(
                            env,
                            ModelSource::Memory(EMBEDDED_HANDPOSE_ONNX),
                            &config.compute,
                        )?)
                    }
                    #[cfg(not(feature = "embed-models"))]
                    {
                        return Err(VisionError::ModelsMissing {
                            palm_path,
                            handpose_path,
                        });
                    }
                }
            }
            LandmarkBackend::HandNet => {
                let hand_net_path = models_dir.join(HAND_NET_MODEL_NAME);
                if hand_net_path.is_file() {
                    Stage2Estimator::HandNet(HandNetSession::load_from_source(
                        env,
                        ModelSource::File(&hand_net_path),
                        &config.compute,
                    )?)
                } else {
                    #[cfg(feature = "embed-handnet")]
                    {
                        Stage2Estimator::HandNet(HandNetSession::load_from_source(
                            env,
                            ModelSource::Memory(EMBEDDED_HAND_NET_ONNX),
                            &config.compute,
                        )?)
                    }
                    #[cfg(not(feature = "embed-handnet"))]
                    {
                        return Err(VisionError::HandNetModelMissing {
                            model_path: hand_net_path,
                        });
                    }
                }
            }
        };

        Ok((palm, stage2))
    }

    pub fn load(
        palm_model_path: &Path,
        handpose_model_path: &Path,
        config: &AppConfig,
    ) -> Result<Self, VisionError> {
        if !palm_model_path.is_file() || !handpose_model_path.is_file() {
            return Err(VisionError::ModelsMissing {
                palm_path: PathBuf::from(palm_model_path),
                handpose_path: PathBuf::from(handpose_model_path),
            });
        }
        Self::init_from_sources(
            ModelSource::File(palm_model_path),
            ModelSource::File(handpose_model_path),
            config,
        )
    }

    pub fn load_from_bytes(
        palm_bytes: &[u8],
        handpose_bytes: &[u8],
        config: &AppConfig,
    ) -> Result<Self, VisionError> {
        Self::init_from_sources(
            ModelSource::Memory(palm_bytes),
            ModelSource::Memory(handpose_bytes),
            config,
        )
    }

    fn init_from_sources(
        palm_src: ModelSource<'_>,
        handpose_src: ModelSource<'_>,
        config: &AppConfig,
    ) -> Result<Self, VisionError> {
        let env = ort::init().with_name("airbornesis").build()?;
        let palm = PalmDetector::load_from_source(&env, palm_src, &config.compute)?;
        let handpose =
            HandLandmarkEstimator::load_from_source(&env, handpose_src, &config.compute)?;
        let active_provider_name = handpose.active_provider().to_string();

        Ok(Self {
            _env: env,
            palm,
            stage2: Stage2Estimator::MediaPipe(handpose),
            active_backend: LandmarkBackend::MediaPipe,
            mode: TrackingMode::Searching,
            prev_roi: None,
            prev_unmirrored_lm: None,
            last_slot_recovery_at: None,
            tracker: PalmAcquisitionTracker::default(),
            low_conf_streak: 0,
            idle_since: Instant::now(),
            last_search_at: None,
            active_provider_name,
        })
    }

    #[must_use]
    pub const fn mode(&self) -> TrackingMode {
        self.mode
    }

    #[must_use]
    pub fn active_provider_name(&self) -> &str {
        &self.active_provider_name
    }

    #[must_use]
    pub const fn active_backend(&self) -> LandmarkBackend {
        self.active_backend
    }

    #[must_use]
    const fn tracking_roi_scale(&self) -> f32 {
        match self.active_backend {
            LandmarkBackend::MediaPipe => 2.0,
            LandmarkBackend::HandNet => HAND_NET_TRACKING_ROI_SCALE,
        }
    }

    #[cfg(feature = "dev-capture")]
    #[must_use]
    pub fn ort_environment(&self) -> &Environment {
        &self._env
    }

    #[cfg(feature = "dev-capture")]
    pub fn detect_palm_roi_filtered(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        crowd_filter: bool,
    ) -> Result<(Option<HandRoi>, f32), VisionError> {
        let opts = PalmSelectOptions {
            prev_center: None,
            min_box_px: if crowd_filter {
                CROWD_MIN_FOREGROUND_NORM * width.min(height) as f32
            } else {
                0.0
            },
            prefer_foreground_size: true,
        };
        let t0 = Instant::now();
        let det = self.palm.detect_filtered(rgb, width, height, opts)?;
        let palm_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok((det.map(|d| HandRoi::from_palm_detection(&d)), palm_ms))
    }

    pub fn reset_tracking(&mut self) {
        self.mode = TrackingMode::Searching;
        self.prev_roi = None;
        self.prev_unmirrored_lm = None;
        self.last_slot_recovery_at = None;
        self.tracker.hard_reset();
        self.low_conf_streak = 0;
        self.idle_since = Instant::now();
        self.last_search_at = None;
    }

    fn soft_reset_to_searching(&mut self, now: Instant) {
        self.mode = TrackingMode::Searching;
        self.prev_roi = None;
        self.prev_unmirrored_lm = None;
        self.tracker.on_soft_reset(now);
        self.low_conf_streak = 0;
        self.idle_since = now;
        self.last_search_at = None;
    }

    pub fn process_rgb24(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        config: &AppConfig,
    ) -> Result<VisionOutput, VisionError> {
        let total_start = Instant::now();

        match self.mode {
            TrackingMode::Searching => {
                if self.should_throttle_idle(config, total_start) {
                    return Ok(VisionOutput {
                        landmarks: None,
                        action_hint: None,
                        roi: None,
                        timings: VisionTimings {
                            mode: TrackingMode::Searching,
                            palm_ms: 0.0,
                            landmark_ms: 0.0,
                            total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                            throttled_idle: true,
                        },
                    });
                }
                self.last_search_at = Some(total_start);

                let palm_opts = self.tracker.select_options(
                    width,
                    height,
                    config.camera.crowd_filter,
                    total_start,
                );
                let palm_start = Instant::now();
                let detection = self.palm.detect_filtered(rgb, width, height, palm_opts)?;
                let palm_ms = palm_start.elapsed().as_secs_f32() * 1000.0;

                let Some(det) = detection else {
                    return Ok(VisionOutput {
                        landmarks: None,
                        action_hint: None,
                        roi: None,
                        timings: VisionTimings {
                            mode: TrackingMode::Searching,
                            palm_ms,
                            landmark_ms: 0.0,
                            total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                            throttled_idle: false,
                        },
                    });
                };

                let roi = HandRoi::from_palm_detection(&det);
                let lm_start = Instant::now();
                let (raw_lm, action_hint) =
                    self.stage2.estimate_unmirrored(rgb, width, height, &roi)?;
                let landmark_ms = lm_start.elapsed().as_secs_f32() * 1000.0;

                if raw_lm.confidence >= HAND_CONFIDENCE_THRESHOLD {
                    let confirm_now = Instant::now();
                    self.mode = TrackingMode::Tracking;
                    self.low_conf_streak = 0;
                    self.idle_since = confirm_now;
                    self.tracker.on_acquisition_confirmed(
                        width,
                        height,
                        det,
                        unmirrored_palm_center(&raw_lm, width, height),
                        config.camera.crowd_filter,
                        confirm_now,
                    );
                    self.prev_roi = Some(HandRoi::from_landmarks_stabilized_with_scale(
                        &raw_lm.points,
                        width,
                        height,
                        None,
                        self.tracking_roi_scale(),
                    ));
                    self.prev_unmirrored_lm = Some(raw_lm.points);
                    let output_lm = apply_mirror(raw_lm, config.camera.mirror_horizontal);
                    return Ok(VisionOutput {
                        landmarks: Some(output_lm),
                        action_hint,
                        roi: Some(roi),
                        timings: VisionTimings {
                            mode: TrackingMode::Tracking,
                            palm_ms,
                            landmark_ms,
                            total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                            throttled_idle: false,
                        },
                    });
                }

                Ok(VisionOutput {
                    landmarks: None,
                    action_hint: None,
                    roi: Some(roi),
                    timings: VisionTimings {
                        mode: TrackingMode::Searching,
                        palm_ms,
                        landmark_ms,
                        total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                        throttled_idle: false,
                    },
                })
            }
            TrackingMode::Tracking => {
                if !self.tracker.matches_dimensions(width, height) {
                    self.reset_tracking();
                    return self.process_rgb24(rgb, width, height, config);
                }
                let Some(mut roi) = self.prev_roi else {
                    self.reset_tracking();
                    return self.process_rgb24(rgb, width, height, config);
                };

                let lm_start = Instant::now();
                let (mut raw_lm, mut action_hint) =
                    self.stage2.estimate_unmirrored(rgb, width, height, &roi)?;
                let mut landmark_ms = lm_start.elapsed().as_secs_f32() * 1000.0;

                if raw_lm.confidence < HAND_CONFIDENCE_THRESHOLD {
                    self.low_conf_streak = self.low_conf_streak.saturating_add(1);
                    if self.low_conf_streak >= TRACKING_LOSS_FRAMES {
                        self.soft_reset_to_searching(Instant::now());
                    }
                    return Ok(VisionOutput {
                        landmarks: None,
                        action_hint: None,
                        roi: self.prev_roi,
                        timings: VisionTimings {
                            mode: self.mode,
                            palm_ms: 0.0,
                            landmark_ms,
                            total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                            throttled_idle: false,
                        },
                    });
                }

                let confirm_now = Instant::now();
                let mut palm_ms = 0.0_f32;
                if let Some(prev_pts) = self.prev_unmirrored_lm
                    && detect_finger_slot_swap(&prev_pts, &raw_lm.points)
                    && self.last_slot_recovery_at.is_none_or(|at| {
                        confirm_now.saturating_duration_since(at) >= SLOT_SWAP_RECOVERY_COOLDOWN
                    })
                {
                    self.last_slot_recovery_at = Some(confirm_now);
                    let palm_opts = self.tracker.select_options(
                        width,
                        height,
                        config.camera.crowd_filter,
                        confirm_now,
                    );
                    let palm_start = Instant::now();
                    let reanchor_det = self.palm.detect_filtered(rgb, width, height, palm_opts)?;
                    palm_ms = palm_start.elapsed().as_secs_f32() * 1000.0;
                    if let Some(det) = reanchor_det {
                        let fresh_roi = HandRoi::from_palm_detection(&det);
                        let retry_start = Instant::now();
                        let (recovered, recovered_action) = self
                            .stage2
                            .estimate_unmirrored(rgb, width, height, &fresh_roi)?;
                        landmark_ms += retry_start.elapsed().as_secs_f32() * 1000.0;
                        if recovered.confidence >= HAND_CONFIDENCE_THRESHOLD {
                            raw_lm = recovered;
                            action_hint = recovered_action;
                            roi = fresh_roi;
                            self.prev_roi = None;
                        }
                    }
                }

                self.low_conf_streak = 0;
                self.idle_since = confirm_now;
                self.tracker.on_tracking_confirmed(
                    width,
                    height,
                    unmirrored_palm_center(&raw_lm, width, height),
                    config.camera.crowd_filter,
                    confirm_now,
                );
                self.prev_roi = Some(HandRoi::from_landmarks_stabilized_with_scale(
                    &raw_lm.points,
                    width,
                    height,
                    self.prev_roi,
                    self.tracking_roi_scale(),
                ));
                self.prev_unmirrored_lm = Some(raw_lm.points);
                let output_lm = apply_mirror(raw_lm, config.camera.mirror_horizontal);

                Ok(VisionOutput {
                    landmarks: Some(output_lm),
                    action_hint,
                    roi: Some(roi),
                    timings: VisionTimings {
                        mode: TrackingMode::Tracking,
                        palm_ms,
                        landmark_ms,
                        total_ms: total_start.elapsed().as_secs_f32() * 1000.0,
                        throttled_idle: false,
                    },
                })
            }
        }
    }

    fn should_throttle_idle(&self, config: &AppConfig, now: Instant) -> bool {
        let idle_elapsed_ms = now.duration_since(self.idle_since).as_millis() as u32;
        if idle_elapsed_ms < config.camera.idle_timeout_ms {
            return false;
        }
        let Some(last) = self.last_search_at else {
            return false;
        };
        let min_interval_s = 1.0 / config.camera.idle_search_fps.clamp(1, 30) as f32;
        now.duration_since(last).as_secs_f32() < min_interval_s
    }
}

#[derive(Debug, Clone, Default)]
struct PalmAcquisitionTracker {
    frame_dims: Option<(u32, u32)>,
    last_center: Option<Vec2>,
    pending_palm_norm: Option<f32>,
    lost_at: Option<Instant>,
    tracking_started_at: Option<Instant>,
    last_seen_at: Option<Instant>,
    locked_palm_norm: Option<f32>,
}

impl PalmAcquisitionTracker {
    fn hard_reset(&mut self) {
        *self = Self::default();
    }

    fn matches_dimensions(&self, width: u32, height: u32) -> bool {
        self.frame_dims.is_none_or(|dims| dims == (width, height))
    }

    fn sync_dimensions(&mut self, width: u32, height: u32) {
        if !self.matches_dimensions(width, height) {
            self.hard_reset();
        }
        self.frame_dims = Some((width, height));
    }

    fn on_soft_reset(&mut self, now: Instant) {
        self.lost_at = self.last_center.map(|_| now);
        self.tracking_started_at = None;
        self.pending_palm_norm = None;
    }

    fn select_options(
        &mut self,
        width: u32,
        height: u32,
        crowd_filter: bool,
        now: Instant,
    ) -> PalmSelectOptions {
        self.sync_dimensions(width, height);

        if let Some(lost_at) = self.lost_at
            && now.saturating_duration_since(lost_at) >= PALM_MEMORY_TTL
        {
            self.last_center = None;
            self.lost_at = None;
            self.pending_palm_norm = None;
        }

        if !crowd_filter {
            self.locked_palm_norm = None;
            return PalmSelectOptions {
                prev_center: self.last_center,
                min_box_px: 0.0,
                prefer_foreground_size: true,
            };
        }

        if let (Some(_), Some(last_seen)) = (self.locked_palm_norm, self.last_seen_at)
            && now.saturating_duration_since(last_seen) >= CROWD_LOCK_EXPIRY
        {
            self.locked_palm_norm = None;
        }

        let min_norm = match self.locked_palm_norm {
            Some(locked) => (locked * CROWD_LOCK_SCALE_RATIO)
                .clamp(CROWD_MIN_FOREGROUND_NORM, CROWD_LOCK_MAX_FLOOR_NORM),
            None => CROWD_MIN_FOREGROUND_NORM,
        };
        let min_dim = width.min(height) as f32;
        let min_box_px = if min_dim > 0.0 {
            min_norm * min_dim
        } else {
            0.0
        };

        PalmSelectOptions {
            prev_center: self.last_center,
            min_box_px,
            prefer_foreground_size: true,
        }
    }

    fn on_acquisition_confirmed(
        &mut self,
        width: u32,
        height: u32,
        det: PalmDetection,
        center_px: Vec2,
        crowd_filter: bool,
        now: Instant,
    ) {
        self.sync_dimensions(width, height);
        self.last_center = Some(center_px);
        self.lost_at = None;
        self.last_seen_at = Some(now);
        self.pending_palm_norm = normalized_palm_size(&det, width, height);
        self.tracking_started_at = Some(now);
        if !crowd_filter {
            self.locked_palm_norm = None;
        }
    }

    fn on_tracking_confirmed(
        &mut self,
        width: u32,
        height: u32,
        center_px: Vec2,
        crowd_filter: bool,
        now: Instant,
    ) {
        self.sync_dimensions(width, height);
        self.last_center = Some(center_px);
        self.lost_at = None;
        self.last_seen_at = Some(now);

        if !crowd_filter {
            self.locked_palm_norm = None;
            return;
        }

        if let (Some(started), Some(pending)) = (self.tracking_started_at, self.pending_palm_norm)
            && now.saturating_duration_since(started) >= CROWD_LOCK_HOLD
        {
            self.locked_palm_norm = Some(match self.locked_palm_norm {
                Some(existing) => existing.max(pending),
                None => pending,
            });
        }
    }
}

fn normalized_palm_size(det: &PalmDetection, width: u32, height: u32) -> Option<f32> {
    let min_dim = width.min(height) as f32;
    if min_dim <= 0.0 || !det.width.is_finite() || !det.height.is_finite() {
        return None;
    }
    Some(det.width.max(det.height).max(0.0) / min_dim)
}

fn unmirrored_palm_center(raw_lm: &HandLandmarks, width: u32, height: u32) -> Vec2 {
    let anchor_norm = raw_lm.palm_anchor();
    Vec2::new(anchor_norm.x * width as f32, anchor_norm.y * height as f32)
}

/// Detects a sudden wrist-relative `+1` / `-1` multi-finger slot swap
/// (e.g. Index snapping onto Middle AND Middle onto Ring under tilt/pinch occlusion)
/// without triggering on whole-hand translations or single-finger curls.
fn detect_finger_slot_swap(prev: &[Vec3; 21], curr: &[Vec3; 21]) -> bool {
    let scale = prev[9].xy().distance(prev[0].xy());
    if !scale.is_finite() || scale < 0.02 {
        return false;
    }
    let inv_s = 1.0 / scale;
    let rel = |pts: &[Vec3; 21], idx: usize| (pts[idx].xy() - pts[0].xy()) * inv_s;

    let p8 = rel(prev, 8);
    let p12 = rel(prev, 12);
    let p16 = rel(prev, 16);
    let c8 = rel(curr, 8);
    let c12 = rel(curr, 12);
    let c16 = rel(curr, 16);

    let d_c8_p8 = c8.distance(p8);
    let d_c8_p12 = c8.distance(p12);
    let d_c12_p12 = c12.distance(p12);
    let d_c12_p16 = c12.distance(p16);

    let plus_one_swap = d_c8_p8 > 0.30
        && d_c8_p12 < 0.34
        && d_c8_p12 < 0.65 * d_c8_p8
        && d_c12_p12 > 0.22
        && d_c12_p16 < 0.38
        && d_c12_p16 < 0.75 * d_c12_p12;

    let d_c12_p8 = c12.distance(p8);
    let d_c16_p16 = c16.distance(p16);
    let d_c16_p12 = c16.distance(p12);

    let minus_one_swap = d_c12_p12 > 0.30
        && d_c12_p8 < 0.34
        && d_c12_p8 < 0.65 * d_c12_p12
        && d_c16_p16 > 0.22
        && d_c16_p12 < 0.38
        && d_c16_p12 < 0.75 * d_c16_p16;

    plus_one_swap || minus_one_swap
}

fn apply_mirror(mut lm: HandLandmarks, mirror_horizontal: bool) -> HandLandmarks {
    if mirror_horizontal {
        for p in &mut lm.points {
            p.x = 1.0 - p.x;
        }
        if let Some(world) = &mut lm.world_points {
            for wp in world.iter_mut() {
                wp.x = -wp.x;
            }
        }
        lm.is_right_hand = !lm.is_right_hand;
    }
    lm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_models_returns_actionable_error_without_panicking() {
        let err = match VisionPipeline::load(
            Path::new("nonexistent_palm.onnx"),
            Path::new("nonexistent_hand.onnx"),
            &AppConfig::default(),
        ) {
            Ok(_) => panic!("missing models must return Err"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("download_models"),
            "error message should guide user: {msg}"
        );
    }

    #[cfg(feature = "embed-models")]
    #[test]
    fn load_from_dir_falls_back_to_embedded_models() {
        let mut cfg = AppConfig::default();
        let mut pipeline = VisionPipeline::load_from_dir(Path::new("nonexistent_models_dir"), &cfg)
            .expect("embedded models must initialize without files on disk");
        assert!(!pipeline.active_provider_name().is_empty());

        cfg.compute.intra_threads = 4;
        pipeline
            .reload_from_dir(Path::new("nonexistent_models_dir"), &cfg)
            .expect("reloading compute settings must reuse existing Environment");
        assert!(!pipeline.active_provider_name().is_empty());
    }

    #[cfg(not(feature = "embed-models"))]
    #[test]
    fn load_from_dir_reports_models_missing_without_embed_feature() {
        let err = match VisionPipeline::load_from_dir(
            Path::new("nonexistent_models_dir"),
            &AppConfig::default(),
        ) {
            Ok(_) => panic!("missing directory must fail when embed-models is off"),
            Err(err) => err,
        };
        assert!(matches!(err, VisionError::ModelsMissing { .. }));

        // Repeated missing-model attempts must never poison ort's single-environment OnceLock.
        let mut hn_cfg = AppConfig::default();
        hn_cfg.compute.landmark_backend = LandmarkBackend::HandNet;
        let err2 = match VisionPipeline::load_from_dir(Path::new("nonexistent_models_dir"), &hn_cfg)
        {
            Ok(_) => panic!("missing HandNet directory must fail"),
            Err(err) => err,
        };
        assert!(matches!(err2, VisionError::ModelsMissing { .. }));

        let err3 = match VisionPipeline::load_from_dir(
            Path::new("nonexistent_models_dir"),
            &AppConfig::default(),
        ) {
            Ok(_) => panic!("second missing MediaPipe attempt must fail cleanly"),
            Err(err) => err,
        };
        assert!(matches!(err3, VisionError::ModelsMissing { .. }));
    }

    #[test]
    fn apply_mirror_flips_x_and_handedness_cleanly() {
        let mut lm = HandLandmarks {
            confidence: 0.95,
            is_right_hand: true,
            ..HandLandmarks::default()
        };
        lm.points[0].x = 0.25;
        let mirrored = apply_mirror(lm, true);
        assert!((mirrored.points[0].x - 0.75).abs() < 1e-6);
        assert!(!mirrored.is_right_hand);
    }

    fn palm_box(size: f32) -> crate::palm::PalmDetection {
        crate::palm::PalmDetection {
            score: 0.90,
            cx: 320.0,
            cy: 240.0,
            width: size,
            height: size,
            keypoints: [Vec2::new(320.0, 240.0); 7],
        }
    }

    #[test]
    fn soft_reset_preserves_palm_memory_until_ttl_and_clears_on_resize_or_hard_reset() {
        use std::time::Duration;

        let t0 = Instant::now();
        let mut tracker = PalmAcquisitionTracker::default();
        let center = Vec2::new(200.0, 220.0);

        tracker.on_acquisition_confirmed(640, 480, palm_box(80.0), center, false, t0);
        tracker.on_soft_reset(t0 + Duration::from_millis(100));

        let within_ttl = tracker.select_options(640, 480, false, t0 + Duration::from_secs(2));
        assert_eq!(within_ttl.prev_center, Some(center));

        let expired = tracker.select_options(640, 480, false, t0 + Duration::from_millis(4200));
        assert_eq!(expired.prev_center, None);

        let center2 = Vec2::new(300.0, 250.0);
        tracker.on_acquisition_confirmed(
            640,
            480,
            palm_box(80.0),
            center2,
            false,
            t0 + Duration::from_secs(5),
        );
        tracker.on_soft_reset(t0 + Duration::from_secs(5));
        let resized = tracker.select_options(1280, 720, false, t0 + Duration::from_secs(6));
        assert_eq!(resized.prev_center, None);

        tracker.on_acquisition_confirmed(
            1280,
            720,
            palm_box(120.0),
            center2,
            false,
            t0 + Duration::from_secs(7),
        );
        tracker.on_soft_reset(t0 + Duration::from_secs(7));
        tracker.hard_reset();
        let reset = tracker.select_options(1280, 720, false, t0 + Duration::from_secs(8));
        assert_eq!(reset.prev_center, None);
    }

    #[test]
    fn crowd_filter_locks_size_only_after_hold_and_caps_floor() {
        use std::time::Duration;

        let t0 = Instant::now();
        let mut tracker = PalmAcquisitionTracker::default();
        let center = Vec2::new(320.0, 240.0);

        let baseline = tracker.select_options(640, 480, true, t0);
        assert!((baseline.min_box_px - 0.055 * 480.0).abs() < 1e-3);

        // Short (< 500 ms) tracking burst must not commit a primary hand-size lock.
        tracker.on_acquisition_confirmed(640, 480, palm_box(144.0), center, true, t0);
        tracker.on_tracking_confirmed(640, 480, center, true, t0 + Duration::from_millis(200));
        tracker.on_soft_reset(t0 + Duration::from_millis(250));
        let still_baseline =
            tracker.select_options(640, 480, true, t0 + Duration::from_millis(300));
        assert!((still_baseline.min_box_px - 0.055 * 480.0).abs() < 1e-3);

        // Normal hand (0.16 * 480 = 76.8 px) held >= 500 ms locks floor at 0.16 * 0.55 = 0.088.
        let t1 = t0 + Duration::from_secs(1);
        tracker.on_acquisition_confirmed(640, 480, palm_box(76.8), center, true, t1);
        tracker.on_tracking_confirmed(640, 480, center, true, t1 + Duration::from_millis(550));
        tracker.on_soft_reset(t1 + Duration::from_millis(600));
        let locked_mid = tracker.select_options(640, 480, true, t1 + Duration::from_millis(700));
        assert!((locked_mid.min_box_px - 0.088 * 480.0).abs() < 1e-2);

        // Larger/closer hand (0.36 * 480 = 172.8 px) upgrades lock, capped at MAX_FLOOR_NORM (0.11).
        let t2 = t1 + Duration::from_secs(1);
        tracker.on_acquisition_confirmed(640, 480, palm_box(172.8), center, true, t2);
        tracker.on_tracking_confirmed(640, 480, center, true, t2 + Duration::from_millis(550));
        tracker.on_soft_reset(t2 + Duration::from_millis(600));
        let capped_floor = tracker.select_options(640, 480, true, t2 + Duration::from_millis(700));
        assert!((capped_floor.min_box_px - 0.11 * 480.0).abs() < 1e-2);

        // Lock expires after 15s without an accepted hand.
        let expired = tracker.select_options(640, 480, true, t2 + Duration::from_secs(16));
        assert!((expired.min_box_px - 0.055 * 480.0).abs() < 1e-3);
    }

    #[test]
    fn slot_swap_detector_triggers_only_on_multi_finger_lateral_shift() {
        use airbornesis_core::Vec3;

        let make_open = |dx: f32| -> [Vec3; 21] {
            let mut pts = [Vec3::ZERO; 21];
            pts[0] = Vec3::new(0.50 + dx, 0.70, 0.0);
            pts[9] = Vec3::new(0.50 + dx, 0.50, 0.0); // scale = 0.20
            pts[8] = Vec3::new(0.42 + dx, 0.32, 0.0);
            pts[12] = Vec3::new(0.50 + dx, 0.28, 0.0);
            pts[16] = Vec3::new(0.58 + dx, 0.32, 0.0);
            pts[20] = Vec3::new(0.65 + dx, 0.38, 0.0);
            pts
        };

        let prev = make_open(0.0);

        // Normal fast whole-hand translation across frame must NOT trigger slot swap.
        let translated = make_open(0.18);
        assert!(!detect_finger_slot_swap(&prev, &translated));

        // Normal single-finger index curl must NOT trigger slot swap.
        let mut curled_idx = prev;
        curled_idx[8] = Vec3::new(0.42, 0.48, 0.0);
        assert!(!detect_finger_slot_swap(&prev, &curled_idx));

        // +1 finger-slot swap: Index lands on Middle, Middle lands on Ring.
        let mut swapped = prev;
        swapped[8] = prev[12];
        swapped[12] = prev[16];
        swapped[16] = prev[20];
        assert!(detect_finger_slot_swap(&prev, &swapped));
    }
}

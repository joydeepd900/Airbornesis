use std::path::{Path, PathBuf};
use std::time::Instant;

use airbornesis_core::{AppConfig, HandLandmarks, Vec2};
use ort::environment::Environment;

use crate::error::VisionError;
use crate::landmarks::HandLandmarkEstimator;
use crate::palm::PalmDetector;
use crate::preprocess::HandRoi;
use crate::session::ModelSource;

#[cfg(feature = "embed-models")]
const EMBEDDED_PALM_ONNX: &[u8] =
    include_bytes!("../../../assets/models/palm_detection_mediapipe_2023feb.onnx");
#[cfg(feature = "embed-models")]
const EMBEDDED_HANDPOSE_ONNX: &[u8] =
    include_bytes!("../../../assets/models/handpose_estimation_mediapipe_2023feb.onnx");

const HAND_CONFIDENCE_THRESHOLD: f32 = 0.50;
const TRACKING_LOSS_FRAMES: u32 = 3;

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
    pub roi: Option<HandRoi>,
    pub timings: VisionTimings,
}

pub struct VisionPipeline {
    _env: Environment,
    palm: PalmDetector,
    handpose: HandLandmarkEstimator,
    mode: TrackingMode,
    prev_roi: Option<HandRoi>,
    prev_palm_center: Option<Vec2>,
    low_conf_streak: u32,
    idle_since: Instant,
    last_search_at: Option<Instant>,
    active_provider_name: String,
}

impl VisionPipeline {
    pub fn load_from_dir(models_dir: &Path, config: &AppConfig) -> Result<Self, VisionError> {
        let env = ort::init().with_name("airbornesis").build()?;
        let (palm, handpose) = Self::build_models_from_dir(&env, models_dir, config)?;
        let active_provider_name = handpose.active_provider().to_string();

        Ok(Self {
            _env: env,
            palm,
            handpose,
            mode: TrackingMode::Searching,
            prev_roi: None,
            prev_palm_center: None,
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
        let (palm, handpose) = Self::build_models_from_dir(&self._env, models_dir, config)?;
        self.active_provider_name = handpose.active_provider().to_string();
        self.palm = palm;
        self.handpose = handpose;
        self.reset_tracking();
        Ok(())
    }

    fn build_models_from_dir(
        env: &Environment,
        models_dir: &Path,
        config: &AppConfig,
    ) -> Result<(PalmDetector, HandLandmarkEstimator), VisionError> {
        let palm_path = models_dir.join("palm_detection_mediapipe_2023feb.onnx");
        let handpose_path = models_dir.join("handpose_estimation_mediapipe_2023feb.onnx");
        if palm_path.is_file() && handpose_path.is_file() {
            let palm = PalmDetector::load_from_source(
                env,
                ModelSource::File(&palm_path),
                &config.compute,
            )?;
            let handpose = HandLandmarkEstimator::load_from_source(
                env,
                ModelSource::File(&handpose_path),
                &config.compute,
            )?;
            return Ok((palm, handpose));
        }

        #[cfg(feature = "embed-models")]
        {
            let palm = PalmDetector::load_from_source(
                env,
                ModelSource::Memory(EMBEDDED_PALM_ONNX),
                &config.compute,
            )?;
            let handpose = HandLandmarkEstimator::load_from_source(
                env,
                ModelSource::Memory(EMBEDDED_HANDPOSE_ONNX),
                &config.compute,
            )?;
            Ok((palm, handpose))
        }
        #[cfg(not(feature = "embed-models"))]
        {
            Err(VisionError::ModelsMissing {
                palm_path,
                handpose_path,
            })
        }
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
            handpose,
            mode: TrackingMode::Searching,
            prev_roi: None,
            prev_palm_center: None,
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

    pub fn reset_tracking(&mut self) {
        self.mode = TrackingMode::Searching;
        self.prev_roi = None;
        self.prev_palm_center = None;
        self.low_conf_streak = 0;
        self.idle_since = Instant::now();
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

                let palm_start = Instant::now();
                let detection = self
                    .palm
                    .detect(rgb, width, height, self.prev_palm_center)?;
                let palm_ms = palm_start.elapsed().as_secs_f32() * 1000.0;

                let Some(det) = detection else {
                    return Ok(VisionOutput {
                        landmarks: None,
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
                let raw_lm = self
                    .handpose
                    .estimate_unmirrored(rgb, width, height, &roi)?;
                let landmark_ms = lm_start.elapsed().as_secs_f32() * 1000.0;

                if raw_lm.confidence >= HAND_CONFIDENCE_THRESHOLD {
                    self.mode = TrackingMode::Tracking;
                    self.low_conf_streak = 0;
                    self.idle_since = Instant::now();
                    self.update_roi_from_unmirrored(&raw_lm, width, height);
                    let output_lm = apply_mirror(raw_lm, config.camera.mirror_horizontal);
                    return Ok(VisionOutput {
                        landmarks: Some(output_lm),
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
                let Some(roi) = self.prev_roi else {
                    self.reset_tracking();
                    return self.process_rgb24(rgb, width, height, config);
                };

                let lm_start = Instant::now();
                let raw_lm = self
                    .handpose
                    .estimate_unmirrored(rgb, width, height, &roi)?;
                let landmark_ms = lm_start.elapsed().as_secs_f32() * 1000.0;

                if raw_lm.confidence < HAND_CONFIDENCE_THRESHOLD {
                    self.low_conf_streak = self.low_conf_streak.saturating_add(1);
                    if self.low_conf_streak >= TRACKING_LOSS_FRAMES {
                        self.reset_tracking();
                    }
                    return Ok(VisionOutput {
                        landmarks: None,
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

                self.low_conf_streak = 0;
                self.idle_since = Instant::now();
                self.update_roi_from_unmirrored(&raw_lm, width, height);
                let output_lm = apply_mirror(raw_lm, config.camera.mirror_horizontal);

                Ok(VisionOutput {
                    landmarks: Some(output_lm),
                    roi: Some(roi),
                    timings: VisionTimings {
                        mode: TrackingMode::Tracking,
                        palm_ms: 0.0,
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

    fn update_roi_from_unmirrored(&mut self, raw_lm: &HandLandmarks, width: u32, height: u32) {
        let anchor_norm = raw_lm.palm_anchor();
        self.prev_palm_center = Some(Vec2::new(
            anchor_norm.x * width as f32,
            anchor_norm.y * height as f32,
        ));
        self.prev_roi = Some(HandRoi::from_landmarks(&raw_lm.points, width, height));
    }
}

fn apply_mirror(mut lm: HandLandmarks, mirror_horizontal: bool) -> HandLandmarks {
    if mirror_horizontal {
        for p in &mut lm.points {
            p.x = 1.0 - p.x;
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
}

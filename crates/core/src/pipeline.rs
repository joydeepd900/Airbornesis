use crate::actions::{ActionBatch, GestureState};
use crate::config::AppConfig;
use crate::filter::{
    DwellPointerFilter, LandmarkOneEuroFilter, OneEuroFilter2D, OneEuroParams, PointerFilter,
};
use crate::gesture_fsm::GestureStateMachine;
use crate::landmarks::HandLandmarks;
use crate::math::Vec2;
use crate::personal_click::PersonalClickProfile;

/// Complete pure-Rust core processing pipeline combining pointer filtering,
/// touchpad ballistics, and the gesture state machine.
pub struct CorePipeline {
    filter: Box<dyn PointerFilter>,
    landmark_filter: LandmarkOneEuroFilter,
    latest_landmarks: Option<HandLandmarks>,
    one_euro_override: bool,
    fsm: GestureStateMachine,
}

fn build_pointer_filter(pointer: &crate::config::PointerConfig) -> Box<dyn PointerFilter> {
    let params = OneEuroParams::from_pointer_config(pointer);
    if pointer.dwell_damping {
        Box::new(DwellPointerFilter::new(params))
    } else {
        Box::new(OneEuroFilter2D::new(params))
    }
}

impl CorePipeline {
    #[must_use]
    pub fn new(config: AppConfig) -> Self {
        let config = config.validated();
        Self {
            filter: build_pointer_filter(&config.pointer),
            landmark_filter: LandmarkOneEuroFilter::default(),
            latest_landmarks: None,
            one_euro_override: false,
            fsm: GestureStateMachine::new(config),
        }
    }

    #[must_use]
    pub fn with_filter(config: AppConfig, filter: Box<dyn PointerFilter>) -> Self {
        let config = config.validated();
        Self {
            filter,
            landmark_filter: LandmarkOneEuroFilter::default(),
            latest_landmarks: None,
            one_euro_override: true,
            fsm: GestureStateMachine::new(config),
        }
    }

    pub fn update_config(&mut self, config: AppConfig) {
        let config = config.validated();
        if !self.one_euro_override {
            self.filter = build_pointer_filter(&config.pointer);
        }
        if !config.gestures.smooth_landmarks {
            self.landmark_filter.reset();
        }
        self.fsm.update_config(config);
    }

    #[must_use]
    pub const fn state(&self) -> GestureState {
        self.fsm.state()
    }

    #[must_use]
    pub const fn config(&self) -> &AppConfig {
        self.fsm.config()
    }

    #[must_use]
    pub const fn fsm(&self) -> &GestureStateMachine {
        &self.fsm
    }

    #[must_use]
    pub const fn latest_landmarks(&self) -> Option<&HandLandmarks> {
        self.latest_landmarks.as_ref()
    }

    pub fn set_personal_profile(&mut self, profile: Option<PersonalClickProfile>) {
        self.fsm.set_personal_profile(profile);
    }

    #[must_use]
    pub const fn personal_profile(&self) -> Option<&PersonalClickProfile> {
        self.fsm.personal_profile()
    }

    #[must_use]
    pub fn swipe_origin(&self) -> Option<Vec2> {
        self.fsm.swipe_origin()
    }

    #[must_use]
    pub const fn is_volume_glide_active(&self) -> bool {
        self.fsm.is_volume_glide_active()
    }

    pub fn update(&mut self, landmarks: Option<&HandLandmarks>, dt: f32) -> ActionBatch {
        let valid = landmarks.filter(|l| l.is_finite() && l.confidence >= 0.50);
        // Always feed raw (un-prefiltered) palm anchor to PointerFilter so cursor
        // smoothing and predictive lead never double-filter or lag behind gestures.
        let raw_anchor = valid.map_or(Vec2::ZERO, HandLandmarks::palm_anchor);
        let filtered_anchor = match valid {
            Some(_) => self
                .filter
                .update(raw_anchor, dt, valid.map_or(0.0, |l| l.confidence)),
            None => Vec2::ZERO,
        };
        let gesture_lm = valid.map(|lm| {
            if self.fsm.config().gestures.smooth_landmarks {
                self.landmark_filter.update(lm, dt)
            } else {
                *lm
            }
        });

        let prev_state = self.fsm.state();
        let batch =
            self.fsm
                .step_with_raw_anchor(gesture_lm.as_ref(), filtered_anchor, raw_anchor, dt);
        let next_state = self.fsm.state();

        if next_state == GestureState::NoHand && prev_state != GestureState::NoHand {
            self.filter.reset();
            self.landmark_filter.reset();
            self.latest_landmarks = None;
        } else {
            self.latest_landmarks = gesture_lm;
        }
        batch
    }

    pub fn on_pause(&mut self) -> ActionBatch {
        self.filter.reset();
        self.landmark_filter.reset();
        self.latest_landmarks = None;
        self.fsm.on_hand_lost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landmarks::{INDEX_MCP, INDEX_TIP, MIDDLE_MCP, WRIST};
    use crate::math::Vec3;
    use std::sync::{Arc, Mutex};

    struct SpyPointerFilter {
        samples: Arc<Mutex<Vec<Vec2>>>,
        resets: Arc<Mutex<usize>>,
    }

    impl PointerFilter for SpyPointerFilter {
        fn update(&mut self, sample: Vec2, _dt: f32, _confidence: f32) -> Vec2 {
            self.samples.lock().expect("lock samples").push(sample);
            sample
        }

        fn reset(&mut self) {
            *self.resets.lock().expect("lock resets") += 1;
        }
    }

    #[test]
    fn core_pipeline_smooths_gesture_landmarks_without_double_filtering_palm_anchor() {
        let samples = Arc::new(Mutex::new(Vec::new()));
        let resets = Arc::new(Mutex::new(0usize));
        let spy = Box::new(SpyPointerFilter {
            samples: Arc::clone(&samples),
            resets: Arc::clone(&resets),
        });
        let mut cfg = AppConfig::default();
        cfg.gestures.smooth_landmarks = true;
        let mut pipeline = CorePipeline::with_filter(cfg, spy);

        let mut raw_anchors = Vec::new();
        let mut smoothed_tips = Vec::new();
        for i in 0..20 {
            let mut lm = HandLandmarks {
                confidence: 0.96,
                ..Default::default()
            };
            let shift = i as f32 * 0.002;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            lm.points[WRIST] = Vec3::new(0.50 + shift + 0.005 * sign, 0.70, 0.0);
            lm.points[INDEX_MCP] = Vec3::new(0.45 + shift, 0.50, 0.0);
            lm.points[MIDDLE_MCP] = Vec3::new(0.50 + shift, 0.50, 0.0);
            lm.points[INDEX_TIP] = Vec3::new(0.45 + shift + 0.015 * sign, 0.30, 0.0);

            raw_anchors.push(lm.palm_anchor());
            let _ = pipeline.update(Some(&lm), 1.0 / 60.0);
            let smoothed = pipeline
                .latest_landmarks()
                .expect("latest smoothed landmarks recorded");
            smoothed_tips.push(smoothed.points[INDEX_TIP].x - (0.45 + shift));
        }

        let recorded = samples.lock().expect("lock samples");
        assert_eq!(recorded.len(), raw_anchors.len());
        for (got, expected) in recorded.iter().zip(raw_anchors.iter()) {
            assert!(
                (*got - *expected).length() < 1e-6,
                "PointerFilter must receive raw pre-smoothed palm_anchor"
            );
        }
        assert!(
            smoothed_tips[18].abs() < 0.006,
            "gesture landmark filter must attenuate tip chatter (got {})",
            smoothed_tips[18]
        );

        let _ = pipeline.on_pause();
        assert!(pipeline.latest_landmarks().is_none());
        assert!(*resets.lock().expect("lock resets") >= 1);
    }

    #[test]
    fn core_pipeline_feeds_scroll_raw_palm_anchor_without_dwell_or_lead_bounce() {
        use crate::landmarks::{
            INDEX_DIP, INDEX_PIP, MIDDLE_DIP, MIDDLE_PIP, MIDDLE_TIP, PINKY_DIP, PINKY_MCP,
            PINKY_PIP, PINKY_TIP, RING_DIP, RING_MCP, RING_PIP, RING_TIP, THUMB_TIP,
        };
        let make_scroll_hand = |cy: f32| -> HandLandmarks {
            let mut pts = [Vec3::ZERO; 21];
            let s = 0.16_f32;
            let wrist = Vec2::new(0.50, cy + 0.6 * s);
            pts[WRIST] = Vec3::new(wrist.x, wrist.y, 0.0);
            pts[INDEX_MCP] = Vec3::new(0.50 - 0.25 * s, cy - 0.35 * s, 0.0);
            pts[MIDDLE_MCP] = Vec3::new(0.50, cy - 0.4 * s, 0.0);
            pts[RING_MCP] = Vec3::new(0.50 + 0.22 * s, cy - 0.35 * s, 0.0);
            pts[PINKY_MCP] = Vec3::new(0.50 + 0.42 * s, cy - 0.25 * s, 0.0);
            // Index + Middle extended, Ring + Pinky curled
            for &(mcp, pip, dip, tip, ext) in &[
                (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, true),
                (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, true),
                (RING_MCP, RING_PIP, RING_DIP, RING_TIP, false),
                (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, false),
            ] {
                let raw_d = pts[mcp].xy() - wrist;
                let d = raw_d * (1.0 / raw_d.length().max(1e-4));
                let (pr, tr) = if ext { (1.28, 1.88) } else { (1.08, 0.76) };
                let p_pip = wrist + d * (pr * s);
                let p_dip = wrist + d * (0.5 * (pr + tr) * s);
                let p_tip = wrist + d * (tr * s);
                pts[pip] = Vec3::new(p_pip.x, p_pip.y, 0.0);
                pts[dip] = Vec3::new(p_dip.x, p_dip.y, 0.0);
                pts[tip] = Vec3::new(p_tip.x, p_tip.y, 0.0);
            }
            pts[THUMB_TIP] = Vec3::new(wrist.x - 0.7 * s, wrist.y - 0.8 * s, 0.0);
            HandLandmarks {
                points: pts,
                world_points: None,
                confidence: 0.98,
                is_right_hand: true,
            }
        };

        let mut cfg_heavy = AppConfig::default();
        cfg_heavy.pointer.dwell_damping = true;
        cfg_heavy.pointer.smoothness = 1.0;
        cfg_heavy.pointer.predictive_lead_ms = 25;
        let mut cfg_snappy = AppConfig::default();
        cfg_snappy.pointer.dwell_damping = false;
        cfg_snappy.pointer.smoothness = 0.0;
        cfg_snappy.pointer.predictive_lead_ms = 0;

        let mut pipe_heavy = CorePipeline::new(cfg_heavy);
        let mut pipe_snappy = CorePipeline::new(cfg_snappy);

        let dt = 1.0 / 60.0;
        let mut y = 0.65_f32;
        for _ in 0..8 {
            let h = make_scroll_hand(y);
            pipe_heavy.update(Some(&h), dt);
            pipe_snappy.update(Some(&h), dt);
        }
        assert_eq!(pipe_heavy.state(), GestureState::ScrollActive);
        assert_eq!(pipe_snappy.state(), GestureState::ScrollActive);

        // Slow scroll sweep: pointer smoothness/dwell/lead must NOT dampen or skew ScrollActive output.
        let mut sum_heavy = 0i32;
        let mut sum_snappy = 0i32;
        for _ in 0..12 {
            y -= 0.0012;
            let h = make_scroll_hand(y);
            for ev in &pipe_heavy.update(Some(&h), dt) {
                if let crate::ActionEvent::Scroll { dy_hi_res, .. } = *ev {
                    sum_heavy += dy_hi_res;
                }
            }
            for ev in &pipe_snappy.update(Some(&h), dt) {
                if let crate::ActionEvent::Scroll { dy_hi_res, .. } = *ev {
                    sum_snappy += dy_hi_res;
                }
            }
        }
        assert!(
            sum_snappy < -10,
            "expected upward scroll (got {sum_snappy})"
        );
        assert_eq!(
            sum_heavy, sum_snappy,
            "ScrollActive must use dedicated 0-lead filter unaffected by pointer smoothness/dwell/lead"
        );
    }
}

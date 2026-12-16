use crate::actions::{ActionBatch, GestureState};
use crate::config::AppConfig;
use crate::filter::{OneEuroFilter2D, OneEuroParams, PointerFilter};
use crate::gesture_fsm::GestureStateMachine;
use crate::landmarks::HandLandmarks;
use crate::math::Vec2;

/// Complete pure-Rust core processing pipeline combining pointer filtering,
/// touchpad ballistics, and the gesture state machine.
pub struct CorePipeline {
    filter: Box<dyn PointerFilter>,
    one_euro_override: bool,
    fsm: GestureStateMachine,
}

impl CorePipeline {
    #[must_use]
    pub fn new(config: AppConfig) -> Self {
        let config = config.validated();
        let params = OneEuroParams::from_pointer_config(&config.pointer);
        Self {
            filter: Box::new(OneEuroFilter2D::new(params)),
            one_euro_override: false,
            fsm: GestureStateMachine::new(config),
        }
    }

    #[must_use]
    pub fn with_filter(config: AppConfig, filter: Box<dyn PointerFilter>) -> Self {
        let config = config.validated();
        Self {
            filter,
            one_euro_override: true,
            fsm: GestureStateMachine::new(config),
        }
    }

    pub fn update_config(&mut self, config: AppConfig) {
        let config = config.validated();
        if !self.one_euro_override {
            let params = OneEuroParams::from_pointer_config(&config.pointer);
            self.filter = Box::new(OneEuroFilter2D::new(params));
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
    pub fn swipe_origin(&self) -> Option<Vec2> {
        self.fsm.swipe_origin()
    }

    #[must_use]
    pub const fn is_volume_glide_active(&self) -> bool {
        self.fsm.is_volume_glide_active()
    }

    pub fn update(&mut self, landmarks: Option<&HandLandmarks>, dt: f32) -> ActionBatch {
        let filtered_anchor = match landmarks.filter(|l| l.is_finite() && l.confidence >= 0.50) {
            Some(lm) => self.filter.update(lm.palm_anchor(), dt, lm.confidence),
            None => Vec2::ZERO,
        };

        let prev_state = self.fsm.state();
        let batch = self.fsm.step(landmarks, filtered_anchor, dt);
        let next_state = self.fsm.state();

        if next_state == GestureState::NoHand && prev_state != GestureState::NoHand {
            self.filter.reset();
        }
        batch
    }

    pub fn on_pause(&mut self) -> ActionBatch {
        self.filter.reset();
        self.fsm.on_hand_lost()
    }
}

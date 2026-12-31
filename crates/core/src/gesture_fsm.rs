use crate::actions::{ActionBatch, ActionEvent, GestureState, MouseButton, SystemShortcut};
use crate::ballistics::{ActiveZoneMapper, TouchpadBallistics, TouchpadBallisticsParams};
use crate::config::{AppConfig, PointerMode, SwipeHorizontalAction, SwipeVerticalAction};
use crate::filter::{OneEuroFilter2D, OneEuroParams, PointerFilter, ScalarOneEuroFilter};
use crate::landmarks::{
    FingerCurlTracker, FingerPosture, HandLandmarks, INDEX_TIP, PINKY_TIP, PinchRatios,
};
use crate::math::{Vec2, clamp_finite};
use crate::personal_click::PersonalClickProfile;
use crate::ring_buffer::{MoveSample, RingBuffer};

const HAND_LOST_FRAME_LIMIT: u32 = 3;
const PINCH_DOMINANCE_MARGIN: f32 = 0.06;
const DRAG_DISTANCE_THRESHOLD: f32 = 0.025;
const LOOKBACK_CLAMP_PX: i32 = 24;
const SECONDARY_PINCH_MAX_HOLD_S: f64 = 0.45;
const FIST_ENTER_HOLD_S: f32 = 0.049;
const FIST_EXIT_HOLD_S: f32 = 0.032;
const FIST_UNCURL_RATIO: f32 = 1.12;
const SCROLL_ENTER_HOLD_S: f32 = 0.090;
const SCROLL_EXIT_GRACE_S: f32 = 0.080;
const SCROLL_DEADZONE: f32 = 0.0004;
const SCROLL_AXIS_LATCH_THRESHOLD: f32 = 0.005;
const SCROLL_AXIS_BREAK_THRESHOLD: f32 = 0.030;
const SCROLL_AXIS_BREAK_RATIO: f32 = 2.5;
const ZOOM_ENTER_HOLD_S: f32 = 0.085;
const ZOOM_EXIT_GRACE_S: f32 = 0.080;
const ZOOM_IDLE_UNLATCH_S: f32 = 0.30;
const SWIPE_ENTER_HOLD_S: f32 = 0.075;
const SWIPE_EXIT_GRACE_S: f32 = 0.080;
const SCROLL_AXIS_LOCK_RATIO: f32 = 2.2;
const SCROLL_SCALE_UNITS: f32 = 1800.0;
const ZOOM_SCALE_UNITS: f32 = 1800.0;
const ZOOM_DETENT_UNITS: f32 = 120.0;
const ZOOM_REVERSE_HYSTERESIS_UNITS: f32 = 28.0;
const INERTIA_MIN_UNITS_PER_S: f32 = 60.0;
/// Normalized vertical half-height of the locked square virtual anchor box for fingertip swipes.
/// Horizontal half-width scales by `1 / frame_aspect` so the box is a true pixel-space square.
pub const SWIPE_BOX_RADIUS: f32 = 0.085;
/// Normalized half-height alias preserved for existing Pinky-Up callers/tests.
pub const PINKY_SWIPE_BOX_RADIUS: f32 = SWIPE_BOX_RADIUS;
/// Normalized vertical engagement threshold inside Pinky Swipe for continuous Volume glide.
pub const PINKY_VOLUME_ENGAGE_RADIUS: f32 = 0.045;
/// Normalized vertical displacement corresponding to one continuous volume notch (~2% OS volume).
pub const PINKY_VOLUME_STEP_DIST: f32 = 0.015;
const PINKY_VOLUME_MAX_STEPS_PER_FRAME: usize = 4;
const SWIPE_COOLDOWN_S: f64 = 0.55;
/// Number of ordered action classes emitted by `Airbornesis-HandNet`'s ActionHead.
pub const ACTION_HEAD_NUM_CLASSES: usize = 10;
const PINCH_MASK_LEFT: u8 = 1 << 0;
const PINCH_MASK_RIGHT: u8 = 1 << 1;
const PINCH_MASK_MIDDLE: u8 = 1 << 2;

/// Optional multi-task ActionHead softmax probabilities aligned with `PATH_B_CLASS_NAMES`:
/// `0:open_palm, 1:fist, 2:left_pinch, 3:right_pinch, 4:middle_pinch, 5:scroll, 6:zoom,
/// 7:pinky_swipe, 8:index_swipe, 9:no_hand`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionHint {
    pub probs: [f32; ACTION_HEAD_NUM_CLASSES],
}

impl ActionHint {
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.probs.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScrollAxis {
    Horizontal,
    Vertical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwipeBank {
    Pinky,
    Index,
}

impl SwipeBank {
    const fn from_state(state: GestureState) -> Option<Self> {
        match state {
            GestureState::PinkySwipeArmed => Some(Self::Pinky),
            GestureState::IndexSwipeArmed => Some(Self::Index),
            _ => None,
        }
    }

    const fn armed_state(self) -> GestureState {
        match self {
            Self::Pinky => GestureState::PinkySwipeArmed,
            Self::Index => GestureState::IndexSwipeArmed,
        }
    }

    const fn tip_landmark(self) -> usize {
        match self {
            Self::Pinky => PINKY_TIP,
            Self::Index => INDEX_TIP,
        }
    }

    const fn bank_config(
        self,
        cfg: &AppConfig,
    ) -> (bool, SwipeHorizontalAction, SwipeVerticalAction) {
        let use_four_finger = match self {
            Self::Pinky => cfg.gestures.swap_swipe_fingers,
            Self::Index => !cfg.gestures.swap_swipe_fingers,
        };
        if use_four_finger {
            (
                cfg.gestures.enable_four_finger_swipe,
                cfg.gestures.four_finger_swipe_horizontal_action,
                cfg.gestures.four_finger_swipe_vertical_action,
            )
        } else {
            (
                cfg.gestures.enable_three_finger_swipe,
                cfg.gestures.swipe_horizontal_action,
                cfg.gestures.swipe_vertical_action,
            )
        }
    }

    const fn has_enabled_axis(self, cfg: &AppConfig) -> bool {
        let (enabled, horiz, vert) = self.bank_config(cfg);
        enabled
            && (!matches!(horiz, SwipeHorizontalAction::Disabled)
                || !matches!(vert, SwipeVerticalAction::Disabled))
    }

    fn matches_entry_pose(self, postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        match self {
            Self::Pinky => GestureStateMachine::is_pinky_swipe_entry_pose(postures, ext_ratios),
            Self::Index => GestureStateMachine::is_index_swipe_entry_pose(postures, ext_ratios),
        }
    }

    fn matches_active_pose(self, postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        match self {
            Self::Pinky => GestureStateMachine::is_pinky_swipe_active_pose(postures, ext_ratios),
            Self::Index => GestureStateMachine::is_index_swipe_active_pose(postures, ext_ratios),
        }
    }
}

#[derive(Clone, Copy)]
struct FramePose<'a> {
    lm: &'a HandLandmarks,
    anchor: Vec2,
    raw_anchor: Vec2,
    dt: f32,
    postures: [FingerPosture; 4],
    ext_ratios: [f32; 4],
    pinch: PinchRatios,
    raw_pinch: PinchRatios,
}

#[derive(Debug, Clone, Copy)]
struct PendingLeftData {
    start_time_s: f64,
    freeze_anchor: Vec2,
    snap_origin: Option<Vec2>,
    drift_dx: i32,
    drift_dy: i32,
    lookback_abs: Option<Vec2>,
}

#[derive(Debug, Clone, Copy)]
struct LastClickSnap {
    release_time_s: f64,
    release_anchor: Vec2,
    snap_abs: Option<Vec2>,
    since_dx: i32,
    since_dy: i32,
}

/// Deterministic finite-state machine implementing all touchpad-parity gestures.
#[derive(Debug, Clone)]
pub struct GestureStateMachine {
    config: AppConfig,
    state: GestureState,
    ballistics: TouchpadBallistics,
    active_zone: ActiveZoneMapper,
    curl_tracker: FingerCurlTracker,
    move_history: RingBuffer<MoveSample, 16>,
    now_s: f64,
    missing_frames: u32,
    fist_enter_timer_s: f32,
    fist_exit_timer_s: f32,
    scroll_enter_timer_s: f32,
    scroll_exit_timer_s: f32,
    zoom_enter_timer_s: f32,
    zoom_exit_timer_s: f32,
    swipe_enter_timer_s: f32,
    pending_swipe_bank: Option<SwipeBank>,
    swipe_exit_timer_s: f32,
    pending_left: Option<PendingLeftData>,
    last_click_snap: Option<LastClickSnap>,
    personal_profile: Option<PersonalClickProfile>,
    secondary_pinch_start_s: f64,
    pinch_rearm_mask: u8,
    scroll_anchor_filter: OneEuroFilter2D,
    prev_scroll_anchor: Vec2,
    scroll_rem: Vec2,
    scroll_locked_axis: Option<ScrollAxis>,
    scroll_axis_accum: Vec2,
    scroll_cross_accum: f32,
    scroll_main_since_cross: f32,
    inertia_vel: Vec2,
    inertia_rem: Vec2,
    zoom_spread_filter: ScalarOneEuroFilter,
    prev_zoom_spread: f32,
    zoom_rem: f32,
    zoom_ctrl_held: bool,
    zoom_idle_s: f32,
    zoom_last_dir: i8,
    swipe_tip_filter: OneEuroFilter2D,
    swipe_origin: Vec2,
    frame_aspect: f32,
    swipe_cooldown_until_s: f64,
    volume_glide_active: bool,
    prev_volume_y: f32,
    volume_rem: f32,
}

impl GestureStateMachine {
    #[must_use]
    pub fn new(config: AppConfig) -> Self {
        let config = config.validated();
        let ballistics = TouchpadBallistics::new(TouchpadBallisticsParams::from_pointer_config(
            &config.pointer,
        ));
        let active_zone = ActiveZoneMapper::new(config.pointer.active_zone);
        Self {
            config,
            state: GestureState::NoHand,
            ballistics,
            active_zone,
            curl_tracker: FingerCurlTracker::new(),
            move_history: RingBuffer::new(),
            now_s: 0.0,
            missing_frames: 0,
            fist_enter_timer_s: 0.0,
            fist_exit_timer_s: 0.0,
            scroll_enter_timer_s: 0.0,
            scroll_exit_timer_s: 0.0,
            zoom_enter_timer_s: 0.0,
            zoom_exit_timer_s: 0.0,
            swipe_enter_timer_s: 0.0,
            pending_swipe_bank: None,
            swipe_exit_timer_s: 0.0,
            pending_left: None,
            last_click_snap: None,
            personal_profile: None,
            secondary_pinch_start_s: 0.0,
            pinch_rearm_mask: 0,
            scroll_anchor_filter: OneEuroFilter2D::new(OneEuroParams {
                min_cutoff: 3.5,
                beta: 0.25,
                d_cutoff: 1.5,
                lead_tau_s: 0.0,
                lead_v0: 0.20,
                lead_v1: 0.70,
            }),
            prev_scroll_anchor: Vec2::ZERO,
            scroll_rem: Vec2::ZERO,
            scroll_locked_axis: None,
            scroll_axis_accum: Vec2::ZERO,
            scroll_cross_accum: 0.0,
            scroll_main_since_cross: 0.0,
            inertia_vel: Vec2::ZERO,
            inertia_rem: Vec2::ZERO,
            zoom_spread_filter: ScalarOneEuroFilter::new(2.8, 0.15, 1.0),
            prev_zoom_spread: 0.0,
            zoom_rem: 0.0,
            zoom_ctrl_held: false,
            zoom_idle_s: 0.0,
            zoom_last_dir: 0,
            swipe_tip_filter: OneEuroFilter2D::new(OneEuroParams {
                min_cutoff: 7.5,
                beta: 1.5,
                d_cutoff: 2.0,
                lead_tau_s: 0.0,
                lead_v0: 0.20,
                lead_v1: 0.70,
            }),
            swipe_origin: Vec2::ZERO,
            frame_aspect: 4.0 / 3.0,
            swipe_cooldown_until_s: -1.0,
            volume_glide_active: false,
            prev_volume_y: 0.0,
            volume_rem: 0.0,
        }
    }

    pub fn update_config(&mut self, config: AppConfig) {
        let prev_mode = self.config.pointer.mode;
        self.config = config.validated();
        self.ballistics
            .set_params(TouchpadBallisticsParams::from_pointer_config(
                &self.config.pointer,
            ));
        self.active_zone.set_zone(self.config.pointer.active_zone);
        if prev_mode != self.config.pointer.mode {
            self.ballistics.reset();
            self.move_history.clear();
        }
        if let Some(bank) = SwipeBank::from_state(self.state) {
            let (_, _, vert_action) = bank.bank_config(&self.config);
            if !bank.has_enabled_axis(&self.config) || vert_action != SwipeVerticalAction::Volume {
                self.volume_glide_active = false;
                self.volume_rem = 0.0;
            }
        }
    }

    #[must_use]
    pub const fn config(&self) -> &AppConfig {
        &self.config
    }

    #[must_use]
    pub const fn state(&self) -> GestureState {
        self.state
    }

    pub fn set_frame_dimensions(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.frame_aspect = (width as f32 / height as f32).clamp(0.5, 3.0);
        }
    }

    #[must_use]
    pub fn swipe_box_half_extents(&self) -> Vec2 {
        let aspect = self.frame_aspect.clamp(0.5, 3.0);
        Vec2::new(SWIPE_BOX_RADIUS / aspect, SWIPE_BOX_RADIUS)
    }

    #[must_use]
    pub fn swipe_origin(&self) -> Option<Vec2> {
        SwipeBank::from_state(self.state).map(|_| self.swipe_origin)
    }

    #[must_use]
    pub const fn is_volume_glide_active(&self) -> bool {
        SwipeBank::from_state(self.state).is_some() && self.volume_glide_active
    }

    pub fn set_personal_profile(&mut self, profile: Option<PersonalClickProfile>) {
        self.personal_profile = profile.filter(PersonalClickProfile::is_valid);
    }

    #[must_use]
    pub const fn personal_profile(&self) -> Option<&PersonalClickProfile> {
        self.personal_profile.as_ref()
    }

    #[must_use]
    pub fn personal_profile_matches_backend(&self) -> bool {
        self.personal_profile
            .as_ref()
            .is_some_and(|p| p.model_backend == self.config.compute.landmark_backend)
    }

    #[must_use]
    pub const fn ballistics(&self) -> &TouchpadBallistics {
        &self.ballistics
    }

    /// Processes one frame of landmarks and filtered palm anchor, returning a
    /// stack-allocated batch of OS input actions.
    pub fn step(
        &mut self,
        landmarks: Option<&HandLandmarks>,
        filtered_anchor: Vec2,
        dt: f32,
    ) -> ActionBatch {
        let raw_anchor = landmarks.map_or(filtered_anchor, HandLandmarks::palm_anchor);
        self.step_with_raw_anchor(landmarks, filtered_anchor, raw_anchor, dt)
    }

    /// Processes one frame with separate `filtered_anchor` (for cursor motion) and
    /// `raw_anchor` (for dedicated zero-lead 2D scroll filtering).
    pub fn step_with_raw_anchor(
        &mut self,
        landmarks: Option<&HandLandmarks>,
        filtered_anchor: Vec2,
        raw_anchor: Vec2,
        dt: f32,
    ) -> ActionBatch {
        self.step_with_raw_anchor_and_action(landmarks, filtered_anchor, raw_anchor, None, dt)
    }

    /// Processes one frame with optional multi-task `ActionHint` probabilities from `HandNet`.
    /// Hand presence is gated strictly on `landmarks.confidence >= 0.50`; `ActionHint` class 9
    /// (`no_hand`) is treated as neutral and never drops tracking.
    pub fn step_with_raw_anchor_and_action(
        &mut self,
        landmarks: Option<&HandLandmarks>,
        filtered_anchor: Vec2,
        raw_anchor: Vec2,
        action_hint: Option<ActionHint>,
        dt: f32,
    ) -> ActionBatch {
        let mut out = ActionBatch::new();
        let dt = clamp_finite(dt, 1e-3, 0.25, 1.0 / 60.0);
        self.now_s += dt as f64;

        let Some(lm) = landmarks.filter(|l| l.is_finite() && l.confidence >= 0.50) else {
            self.missing_frames = self.missing_frames.saturating_add(1);
            if self.missing_frames >= HAND_LOST_FRAME_LIMIT && self.state != GestureState::NoHand {
                return self.on_hand_lost();
            }
            return out;
        };

        self.missing_frames = 0;
        let anchor = if filtered_anchor.is_finite() {
            filtered_anchor
        } else {
            lm.palm_anchor()
        };
        let raw_anchor = if raw_anchor.is_finite() {
            raw_anchor
        } else {
            lm.palm_anchor()
        };

        let ext_ratios = lm.finger_extension_ratios();
        let postures = self.curl_tracker.update(ext_ratios);
        let raw_pinch = lm.pinch_ratios();
        let pinch = self.effective_pinch(lm, ext_ratios, raw_pinch, action_hint);

        if self.state == GestureState::NoHand {
            self.state = GestureState::Tracking;
            self.ballistics.reset();
            if Self::pointer_pose_open(ext_ratios) {
                self.emit_pointer_move(anchor, dt, &mut out);
            } else {
                let _ = self.ballistics.update(anchor, dt);
            }
            return out;
        }

        let pose = FramePose {
            lm,
            anchor,
            raw_anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
        };

        match self.state {
            GestureState::NoHand => {}
            GestureState::Tracking => {
                self.step_tracking(pose, &mut out);
            }
            GestureState::FistClutch => {
                self.step_fist_clutch(pose);
            }
            GestureState::LeftPinchPending => {
                self.step_left_pinch_pending(pose, &mut out);
            }
            GestureState::LeftDragging => {
                self.step_left_dragging(anchor, dt, pinch, &mut out);
            }
            GestureState::RightPinchPending => {
                self.step_secondary_pinch(
                    MouseButton::Right,
                    pinch.middle,
                    self.config.gestures.pinch_exit_ratio,
                    pose,
                    &mut out,
                );
            }
            GestureState::MiddlePinchPending => {
                self.step_secondary_pinch(
                    MouseButton::Middle,
                    pinch.ring,
                    self.middle_exit_ratio(),
                    pose,
                    &mut out,
                );
            }
            GestureState::ScrollActive => {
                self.step_scroll_active(pose, &mut out);
            }
            GestureState::ZoomActive => {
                self.step_zoom_active(pose, &mut out);
            }
            GestureState::PinkySwipeArmed | GestureState::IndexSwipeArmed => {
                if let Some(bank) = SwipeBank::from_state(self.state) {
                    self.step_swipe_armed(bank, pose, &mut out);
                }
            }
        }

        out
    }

    /// Immediately resets FSM state and emits releases for any held button.
    pub fn on_hand_lost(&mut self) -> ActionBatch {
        let mut out = ActionBatch::new();
        if self.state == GestureState::LeftDragging {
            out.push(ActionEvent::MouseUp(MouseButton::Left));
        }
        if self.state != GestureState::NoHand {
            out.push(ActionEvent::ReleaseAll);
        }
        self.state = GestureState::NoHand;
        self.missing_frames = 0;
        self.reset_timers();
        self.pending_left = None;
        self.last_click_snap = None;
        self.pinch_rearm_mask = 0;
        self.volume_glide_active = false;
        self.prev_volume_y = 0.0;
        self.volume_rem = 0.0;
        self.ballistics.reset();
        self.swipe_tip_filter.reset();
        self.scroll_anchor_filter.reset();
        self.scroll_locked_axis = None;
        self.scroll_axis_accum = Vec2::ZERO;
        self.scroll_cross_accum = 0.0;
        self.scroll_main_since_cross = 0.0;
        self.curl_tracker.reset();
        self.move_history.clear();
        self.zoom_spread_filter.reset();
        self.zoom_ctrl_held = false;
        self.zoom_idle_s = 0.0;
        self.zoom_last_dir = 0;
        self.stop_inertia();
        out
    }

    fn step_tracking(&mut self, pose: FramePose<'_>, out: &mut ActionBatch) {
        let FramePose {
            lm,
            anchor,
            raw_anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
        } = pose;
        self.clear_rearmed_pinches(pinch);
        let all_four_extended = Self::is_open_palm_brake(postures, ext_ratios);
        if all_four_extended {
            self.stop_inertia();
            self.scroll_rem = Vec2::ZERO;
        }

        let all_curled = postures.iter().all(|&p| p == FingerPosture::Curled);
        if all_curled {
            self.stop_inertia();
            self.swipe_enter_timer_s = 0.0;
            self.pending_swipe_bank = None;
            self.fist_enter_timer_s += dt;
            if self.fist_enter_timer_s >= FIST_ENTER_HOLD_S {
                self.enter_fist_clutch();
                return;
            }
        } else {
            self.fist_enter_timer_s = 0.0;
        }

        // Zoom mode takes precedence over 2D Scroll and pinches when thumb + V-spread criteria hold.
        if self.is_zoom_pose(lm, postures, raw_pinch) {
            self.stop_inertia();
            self.scroll_enter_timer_s = 0.0;
            self.swipe_enter_timer_s = 0.0;
            self.pending_swipe_bank = None;
            self.zoom_enter_timer_s += dt;
            if self.zoom_enter_timer_s >= ZOOM_ENTER_HOLD_S {
                self.zoom_enter_timer_s = 0.0;
                self.zoom_exit_timer_s = 0.0;
                self.last_click_snap = None;
                self.zoom_spread_filter.reset();
                self.prev_zoom_spread = self.zoom_spread_filter.update(raw_pinch.index, dt);
                self.zoom_rem = 0.0;
                self.zoom_ctrl_held = false;
                self.zoom_idle_s = 0.0;
                self.zoom_last_dir = 0;
                self.state = GestureState::ZoomActive;
                return;
            }
            // Freeze cursor while locking into zoom pose so target stays centered.
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.move_history.clear();
            return;
        } else {
            self.zoom_enter_timer_s = 0.0;
        }

        // Thumb-agnostic 2D Scroll entry: strict Index+Middle extension prevents clenching-thumb pinches.
        let scroll_pose = self.is_scroll_pose(lm, postures, raw_pinch, ext_ratios);
        let strict_scroll_entry =
            self.is_strict_scroll_entry_pose(lm, postures, raw_pinch, ext_ratios);
        if !all_curled && (strict_scroll_entry || (self.scroll_enter_timer_s > 0.0 && scroll_pose))
        {
            self.swipe_enter_timer_s = 0.0;
            self.pending_swipe_bank = None;
            self.scroll_enter_timer_s += dt;
            if self.scroll_enter_timer_s >= SCROLL_ENTER_HOLD_S {
                self.stop_inertia();
                self.scroll_enter_timer_s = 0.0;
                self.scroll_exit_timer_s = 0.0;
                self.last_click_snap = None;
                self.scroll_anchor_filter.reset();
                self.prev_scroll_anchor = self.scroll_anchor_filter.update(raw_anchor, dt, 1.0);
                self.scroll_rem = Vec2::ZERO;
                self.scroll_locked_axis = None;
                self.scroll_axis_accum = Vec2::ZERO;
                self.scroll_cross_accum = 0.0;
                self.scroll_main_since_cross = 0.0;
                self.state = GestureState::ScrollActive;
                return;
            }
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.move_history.clear();
            return;
        } else {
            self.scroll_enter_timer_s = 0.0;
        }

        // Pinky-Up (3-finger) and Index-Up (4-finger) Virtual Anchor Box Swipe arming.
        // Prioritized ahead of pinches so wrapping the thumb over curled fingers cannot misfire clicks.
        let entry_bank = self.detect_swipe_entry_bank(postures, ext_ratios);
        let held_bank = self.pending_swipe_bank.filter(|b| {
            self.swipe_enter_timer_s > 0.0
                && b.has_enabled_axis(&self.config)
                && b.matches_active_pose(postures, ext_ratios)
        });
        let active_swipe_bank = if self.now_s < self.swipe_cooldown_until_s {
            self.detect_swipe_active_bank(postures, ext_ratios)
        } else {
            entry_bank.or(held_bank)
        };
        if !all_curled && let Some(bank) = active_swipe_bank {
            self.stop_inertia();
            self.scroll_enter_timer_s = 0.0;
            self.zoom_enter_timer_s = 0.0;
            if self.now_s >= self.swipe_cooldown_until_s {
                if self.pending_swipe_bank != Some(bank) || self.swipe_enter_timer_s == 0.0 {
                    self.swipe_tip_filter.reset();
                    self.swipe_enter_timer_s = 0.0;
                    self.pending_swipe_bank = Some(bank);
                }
                let tip_anchor = self.swipe_tip_filter.update(
                    lm.points[bank.tip_landmark()].xy(),
                    dt,
                    lm.confidence,
                );
                self.swipe_enter_timer_s += dt;
                if self.swipe_enter_timer_s >= SWIPE_ENTER_HOLD_S {
                    self.reset_timers();
                    self.last_click_snap = None;
                    self.swipe_origin = tip_anchor;
                    self.volume_glide_active = false;
                    self.prev_volume_y = tip_anchor.y;
                    self.volume_rem = 0.0;
                    self.move_history.clear();
                    self.ballistics.reset();
                    let _ = self.ballistics.update(anchor, dt);
                    self.state = bank.armed_state();
                    return;
                }
            } else {
                self.swipe_enter_timer_s = 0.0;
                self.pending_swipe_bank = None;
            }
            // Hold pointer quiescent while locking virtual anchor box or resting in cooldown,
            // and arm pinch rearm mask so thumb wraps during cooldown cannot click on exit.
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.move_history.clear();
            return;
        } else {
            self.swipe_enter_timer_s = 0.0;
            self.pending_swipe_bank = None;
        }

        // Dominant pinch check (never trigger a pinch while all 4 fingers are curled).
        if !all_curled && let Some(btn) = self.dominant_pinch(pinch, ext_ratios) {
            self.stop_inertia();
            self.scroll_enter_timer_s = 0.0;
            self.zoom_enter_timer_s = 0.0;
            match btn {
                MouseButton::Left => {
                    self.pending_left = Some(self.capture_lookback(anchor));
                    self.state = GestureState::LeftPinchPending;
                    return;
                }
                MouseButton::Right => {
                    self.last_click_snap = None;
                    self.secondary_pinch_start_s = self.now_s;
                    self.state = GestureState::RightPinchPending;
                    return;
                }
                MouseButton::Middle => {
                    self.last_click_snap = None;
                    self.secondary_pinch_start_s = self.now_s;
                    self.state = GestureState::MiddlePinchPending;
                    return;
                }
            }
        }

        self.apply_scroll_inertia(dt, out);
        if Self::pointer_pose_open(ext_ratios) {
            self.emit_pointer_move(anchor, dt, out);
        } else {
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.move_history.clear();
        }
    }

    fn step_fist_clutch(&mut self, pose: FramePose<'_>) {
        let FramePose {
            anchor,
            dt,
            ext_ratios,
            pinch,
            ..
        } = pose;
        if Self::pointer_pose_open(ext_ratios) {
            self.fist_exit_timer_s += dt;
            if self.fist_exit_timer_s >= FIST_EXIT_HOLD_S {
                self.fist_exit_timer_s = 0.0;
                self.fist_enter_timer_s = 0.0;
                self.arm_pinch_rearm_mask(pinch);
                self.ballistics.reset();
                // Prime ballistics with current anchor so first post-clutch frame emits zero jump.
                let _ = self.ballistics.update(anchor, dt);
                self.state = GestureState::Tracking;
            }
        } else {
            self.fist_exit_timer_s = 0.0;
        }
    }

    fn step_left_pinch_pending(&mut self, pose: FramePose<'_>, out: &mut ActionBatch) {
        let FramePose {
            lm,
            anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
            ..
        } = pose;
        let Some(pending) = self.pending_left else {
            self.state = GestureState::Tracking;
            return;
        };

        if postures.iter().all(|&p| p == FingerPosture::Curled) {
            self.pending_left = None;
            self.last_click_snap = None;
            self.arm_pinch_rearm_mask(pinch);
            self.enter_fist_clutch();
            return;
        }

        if self.is_strict_scroll_entry_pose(lm, postures, raw_pinch, ext_ratios) {
            self.pending_left = None;
            self.last_click_snap = None;
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
            return;
        }

        if self.detect_swipe_entry_bank(postures, ext_ratios).is_some() {
            self.pending_left = None;
            self.last_click_snap = None;
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
            return;
        }

        let held_ms = (self.now_s - pending.start_time_s) * 1000.0;
        let moved_dist = anchor.distance(pending.freeze_anchor);

        if pinch.index > self.config.gestures.pinch_exit_ratio {
            // Released before drag threshold -> rewind lookback drift + click once.
            self.emit_lookback_rewind(pending, out);
            out.push(ActionEvent::MouseDown(MouseButton::Left));
            out.push(ActionEvent::MouseUp(MouseButton::Left));
            let snap_origin = pending.snap_origin.unwrap_or(pending.freeze_anchor);
            let snap_abs = pending
                .lookback_abs
                .or_else(|| Some(self.active_zone.map(snap_origin)));
            self.last_click_snap = if self.config.pointer.double_click_snap_ms > 0 {
                Some(LastClickSnap {
                    release_time_s: self.now_s,
                    release_anchor: snap_origin,
                    snap_abs,
                    since_dx: 0,
                    since_dy: 0,
                })
            } else {
                None
            };
            self.pending_left = None;
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
            return;
        }

        if held_ms >= self.config.pointer.drag_hold_ms as f64
            || moved_dist > DRAG_DISTANCE_THRESHOLD
        {
            self.emit_lookback_rewind(pending, out);
            out.push(ActionEvent::MouseDown(MouseButton::Left));
            self.pending_left = None;
            self.last_click_snap = None;
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::LeftDragging;
        }
    }

    fn step_left_dragging(
        &mut self,
        anchor: Vec2,
        dt: f32,
        pinch: PinchRatios,
        out: &mut ActionBatch,
    ) {
        if pinch.index > self.config.gestures.pinch_exit_ratio {
            out.push(ActionEvent::MouseUp(MouseButton::Left));
            self.state = GestureState::Tracking;
            return;
        }
        self.emit_pointer_move(anchor, dt, out);
    }

    fn step_secondary_pinch(
        &mut self,
        button: MouseButton,
        ratio: f32,
        exit_ratio: f32,
        pose: FramePose<'_>,
        out: &mut ActionBatch,
    ) {
        let FramePose {
            lm,
            anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
            ..
        } = pose;
        if postures.iter().all(|&p| p == FingerPosture::Curled) {
            self.arm_pinch_rearm_mask(pinch);
            self.enter_fist_clutch();
            return;
        }

        if self.is_strict_scroll_entry_pose(lm, postures, raw_pinch, ext_ratios) {
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
            return;
        }

        if self.detect_swipe_entry_bank(postures, ext_ratios).is_some() {
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
            return;
        }

        let held_s = self.now_s - self.secondary_pinch_start_s;
        if ratio > exit_ratio {
            if held_s < SECONDARY_PINCH_MAX_HOLD_S {
                out.push(ActionEvent::MouseDown(button));
                out.push(ActionEvent::MouseUp(button));
            }
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
        } else if held_s >= SECONDARY_PINCH_MAX_HOLD_S {
            self.arm_pinch_rearm_mask(pinch);
            self.ballistics.reset();
            let _ = self.ballistics.update(anchor, dt);
            self.state = GestureState::Tracking;
        }
    }

    fn exit_scroll_to_tracking(
        &mut self,
        anchor: Vec2,
        dt: f32,
        pinch: PinchRatios,
        postures: [FingerPosture; 4],
        ext_ratios: [f32; 4],
        force_stop_inertia: bool,
    ) {
        self.arm_pinch_rearm_mask(pinch);
        self.ballistics.reset();
        let _ = self.ballistics.update(anchor, dt);
        self.scroll_anchor_filter.reset();
        self.scroll_rem = Vec2::ZERO;
        self.scroll_exit_timer_s = 0.0;
        self.scroll_locked_axis = None;
        self.scroll_axis_accum = Vec2::ZERO;
        self.scroll_cross_accum = 0.0;
        self.scroll_main_since_cross = 0.0;
        let all_curled = postures.iter().all(|&p| p == FingerPosture::Curled);
        if force_stop_inertia
            || !self.config.gestures.scroll_inertia
            || Self::is_open_palm_brake(postures, ext_ratios)
            || all_curled
        {
            self.stop_inertia();
        }
        self.state = GestureState::Tracking;
    }

    fn apply_scroll_axis_lock(&mut self, dp: Vec2) -> Vec2 {
        if !self.config.gestures.scroll_axis_lock {
            return dp;
        }
        let ax = dp.x.abs();
        let ay = dp.y.abs();
        if self.scroll_locked_axis.is_none() {
            self.scroll_axis_accum += Vec2::new(ax, ay);
            if self.scroll_axis_accum.y >= SCROLL_AXIS_LATCH_THRESHOLD
                && self.scroll_axis_accum.y > SCROLL_AXIS_LOCK_RATIO * self.scroll_axis_accum.x
            {
                self.scroll_locked_axis = Some(ScrollAxis::Vertical);
                self.scroll_cross_accum = 0.0;
                self.scroll_main_since_cross = 0.0;
            } else if self.scroll_axis_accum.x >= SCROLL_AXIS_LATCH_THRESHOLD
                && self.scroll_axis_accum.x > SCROLL_AXIS_LOCK_RATIO * self.scroll_axis_accum.y
            {
                self.scroll_locked_axis = Some(ScrollAxis::Horizontal);
                self.scroll_cross_accum = 0.0;
                self.scroll_main_since_cross = 0.0;
            }
        }

        match self.scroll_locked_axis {
            None => {
                if ay > SCROLL_AXIS_LOCK_RATIO * ax {
                    Vec2::new(0.0, dp.y)
                } else if ax > SCROLL_AXIS_LOCK_RATIO * ay {
                    Vec2::new(dp.x, 0.0)
                } else {
                    dp
                }
            }
            Some(axis) => {
                let (main_mag, cross_mag, orth_axis) = match axis {
                    ScrollAxis::Vertical => (ay, ax, ScrollAxis::Horizontal),
                    ScrollAxis::Horizontal => (ax, ay, ScrollAxis::Vertical),
                };
                if main_mag > SCROLL_AXIS_BREAK_RATIO * cross_mag && cross_mag < 0.003 {
                    self.scroll_cross_accum = 0.0;
                    self.scroll_main_since_cross = 0.0;
                } else {
                    self.scroll_cross_accum += cross_mag;
                    self.scroll_main_since_cross += main_mag;
                    if self.scroll_cross_accum >= SCROLL_AXIS_BREAK_THRESHOLD
                        && self.scroll_cross_accum
                            > SCROLL_AXIS_BREAK_RATIO * self.scroll_main_since_cross
                    {
                        self.scroll_locked_axis = Some(orth_axis);
                        self.scroll_axis_accum = Vec2::ZERO;
                        self.scroll_cross_accum = 0.0;
                        self.scroll_main_since_cross = 0.0;
                        return match orth_axis {
                            ScrollAxis::Vertical => Vec2::new(0.0, dp.y),
                            ScrollAxis::Horizontal => Vec2::new(dp.x, 0.0),
                        };
                    }
                }
                match axis {
                    ScrollAxis::Vertical => Vec2::new(0.0, dp.y),
                    ScrollAxis::Horizontal => Vec2::new(dp.x, 0.0),
                }
            }
        }
    }

    fn step_scroll_active(&mut self, pose: FramePose<'_>, out: &mut ActionBatch) {
        let FramePose {
            lm,
            anchor,
            raw_anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
        } = pose;
        let all_curled = postures.iter().all(|&p| p == FingerPosture::Curled);
        let open_palm = Self::is_open_palm_brake(postures, ext_ratios);
        let fingers_lowered =
            postures[0] != FingerPosture::Extended && postures[1] != FingerPosture::Extended;
        let switching_to_zoom = self.is_zoom_pose_from_scroll(lm, postures, raw_pinch);
        if !self.config.gestures.enable_scroll
            || open_palm
            || all_curled
            || fingers_lowered
            || switching_to_zoom
        {
            self.exit_scroll_to_tracking(
                anchor,
                dt,
                pinch,
                postures,
                ext_ratios,
                switching_to_zoom,
            );
            return;
        }

        if !self.is_scroll_active_pose(postures, ext_ratios) {
            self.scroll_exit_timer_s += dt;
            if self.scroll_exit_timer_s >= SCROLL_EXIT_GRACE_S {
                self.exit_scroll_to_tracking(anchor, dt, pinch, postures, ext_ratios, false);
            }
            return;
        }
        self.scroll_exit_timer_s = 0.0;

        let scroll_anchor = self
            .scroll_anchor_filter
            .update(raw_anchor, dt, lm.confidence);
        let raw_dp = scroll_anchor - self.prev_scroll_anchor;
        let d = raw_dp.length();
        if !d.is_finite() || d <= SCROLL_DEADZONE {
            return;
        }
        let dp_follower = raw_dp * ((d - SCROLL_DEADZONE) / d);
        self.prev_scroll_anchor += dp_follower;

        let dp = self.apply_scroll_axis_lock(dp_follower);

        // Image coordinates have +y downward and +x rightward.
        // Natural scrolling: hand UP (dp.y < 0) -> content UP -> wheel down (negative dy_hi_res);
        // hand RIGHT (dp.x > 0) -> content RIGHT -> wheel left (negative dx_hi_res).
        let y_sign = if self.config.gestures.scroll_natural {
            1.0
        } else {
            -1.0
        };
        let x_sign = -y_sign;
        let speed = self.config.gestures.scroll_speed;

        let raw_x = x_sign * speed * dp.x * SCROLL_SCALE_UNITS;
        let raw_y = y_sign * speed * dp.y * SCROLL_SCALE_UNITS;

        self.scroll_rem.x += raw_x;
        self.scroll_rem.y += raw_y;
        let dx_hi_res = self.scroll_rem.x.trunc() as i32;
        let dy_hi_res = self.scroll_rem.y.trunc() as i32;
        self.scroll_rem.x -= dx_hi_res as f32;
        self.scroll_rem.y -= dy_hi_res as f32;

        // Avoid injecting a release spike right as Ring/Pinky start uncurling.
        if self.config.gestures.scroll_inertia && ext_ratios[2] < 1.04 && ext_ratios[3] < 1.04 {
            let inst_vel = Vec2::new(raw_x / dt, raw_y / dt);
            self.inertia_vel = self.inertia_vel * 0.65 + inst_vel * 0.35;
        }

        if dx_hi_res != 0 || dy_hi_res != 0 {
            out.push(ActionEvent::Scroll {
                dx_hi_res,
                dy_hi_res,
            });
        }
    }

    fn exit_zoom_to_tracking(
        &mut self,
        anchor: Vec2,
        dt: f32,
        pinch: PinchRatios,
        out: &mut ActionBatch,
    ) {
        if self.zoom_ctrl_held {
            out.push(ActionEvent::ZoomModifier(false));
            self.zoom_ctrl_held = false;
        }
        self.zoom_idle_s = 0.0;
        self.zoom_last_dir = 0;
        self.zoom_exit_timer_s = 0.0;
        self.arm_pinch_rearm_mask(pinch);
        self.ballistics.reset();
        let _ = self.ballistics.update(anchor, dt);
        self.zoom_spread_filter.reset();
        self.zoom_rem = 0.0;
        self.state = GestureState::Tracking;
    }

    fn step_zoom_active(&mut self, pose: FramePose<'_>, out: &mut ActionBatch) {
        let FramePose {
            lm,
            anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            raw_pinch,
            ..
        } = pose;
        let all_curled = postures.iter().all(|&p| p == FingerPosture::Curled);
        let open_palm = Self::is_open_palm_brake(postures, ext_ratios);
        if !self.config.gestures.enable_zoom || open_palm || all_curled {
            self.exit_zoom_to_tracking(anchor, dt, pinch, out);
            return;
        }

        let zoom_broken = postures[0] != FingerPosture::Extended
            || postures[1] != FingerPosture::Extended
            || ext_ratios[2] > 1.15
            || ext_ratios[3] > 1.15
            || lm.index_middle_spread() <= 0.22;

        if zoom_broken {
            self.zoom_exit_timer_s += dt;
            if self.zoom_exit_timer_s >= ZOOM_EXIT_GRACE_S {
                self.exit_zoom_to_tracking(anchor, dt, pinch, out);
            }
            return;
        }
        self.zoom_exit_timer_s = 0.0;

        let smoothed_spread = self.zoom_spread_filter.update(raw_pinch.index, dt);
        let delta_spread = smoothed_spread - self.prev_zoom_spread;
        self.prev_zoom_spread = smoothed_spread;
        let scaled_delta = delta_spread * ZOOM_SCALE_UNITS * self.config.gestures.zoom_speed;
        if scaled_delta.is_finite() {
            self.zoom_rem += scaled_delta;
        }

        let pos_thresh = ZOOM_DETENT_UNITS
            + if self.zoom_last_dir < 0 {
                ZOOM_REVERSE_HYSTERESIS_UNITS
            } else {
                0.0
            };
        let neg_thresh = -(ZOOM_DETENT_UNITS
            + if self.zoom_last_dir > 0 {
                ZOOM_REVERSE_HYSTERESIS_UNITS
            } else {
                0.0
            });
        let detents = if self.zoom_rem >= pos_thresh || self.zoom_rem <= neg_thresh {
            (self.zoom_rem / ZOOM_DETENT_UNITS).trunc() as i32
        } else {
            0
        };
        if detents != 0 {
            self.zoom_last_dir = if detents > 0 { 1 } else { -1 };
            let delta_hi_res = detents * (ZOOM_DETENT_UNITS as i32);
            self.zoom_rem -= delta_hi_res as f32;
            if !self.zoom_ctrl_held {
                out.push(ActionEvent::ZoomModifier(true));
                self.zoom_ctrl_held = true;
            }
            self.zoom_idle_s = 0.0;
            out.push(ActionEvent::ZoomWheel { delta_hi_res });
        } else if self.zoom_ctrl_held {
            self.zoom_idle_s += dt;
            if self.zoom_idle_s >= ZOOM_IDLE_UNLATCH_S {
                out.push(ActionEvent::ZoomModifier(false));
                self.zoom_ctrl_held = false;
                self.zoom_idle_s = 0.0;
                self.zoom_rem = 0.0;
                self.zoom_last_dir = 0;
            }
        }
    }

    fn exit_swipe_to_tracking(&mut self, anchor: Vec2, dt: f32, pinch: PinchRatios) {
        self.arm_pinch_rearm_mask(pinch);
        self.reset_timers();
        self.volume_glide_active = false;
        self.prev_volume_y = 0.0;
        self.volume_rem = 0.0;
        self.move_history.clear();
        self.ballistics.reset();
        let _ = self.ballistics.update(anchor, dt);
        self.state = GestureState::Tracking;
    }

    fn emit_volume_glide(&mut self, dy: f32, out: &mut ActionBatch) {
        if !dy.is_finite() {
            return;
        }
        self.volume_rem += -dy / PINKY_VOLUME_STEP_DIST;
        let whole = self.volume_rem.trunc() as i32;
        if whole != 0 {
            self.volume_rem = (self.volume_rem - whole as f32).clamp(-1.0, 1.0);
            let limit = PINKY_VOLUME_MAX_STEPS_PER_FRAME as i32;
            let steps = whole.clamp(-limit, limit);
            let sc = if steps > 0 {
                SystemShortcut::VolumeUp
            } else {
                SystemShortcut::VolumeDown
            };
            for _ in 0..steps.unsigned_abs() {
                out.push(ActionEvent::Shortcut(sc));
            }
        }
    }

    fn step_swipe_armed(&mut self, bank: SwipeBank, pose: FramePose<'_>, out: &mut ActionBatch) {
        let FramePose {
            lm,
            anchor,
            dt,
            postures,
            ext_ratios,
            pinch,
            ..
        } = pose;
        let (enabled, horiz_action, vert_action) = bank.bank_config(&self.config);
        let horiz_enabled = !matches!(horiz_action, SwipeHorizontalAction::Disabled);
        let vert_enabled = !matches!(vert_action, SwipeVerticalAction::Disabled);
        if !enabled || (!horiz_enabled && !vert_enabled) {
            self.exit_swipe_to_tracking(anchor, dt, pinch);
            return;
        }

        let all_curled = postures.iter().all(|&p| p == FingerPosture::Curled);
        let open_palm = Self::is_open_palm_brake(postures, ext_ratios);
        if all_curled || open_palm {
            self.exit_swipe_to_tracking(anchor, dt, pinch);
            return;
        }

        if bank.matches_active_pose(postures, ext_ratios) {
            self.swipe_exit_timer_s = 0.0;
        } else {
            self.swipe_exit_timer_s += dt;
            if self.swipe_exit_timer_s >= SWIPE_EXIT_GRACE_S {
                self.exit_swipe_to_tracking(anchor, dt, pinch);
            }
            return;
        }

        let tip_anchor =
            self.swipe_tip_filter
                .update(lm.points[bank.tip_landmark()].xy(), dt, lm.confidence);

        if self.volume_glide_active && vert_action != SwipeVerticalAction::Volume {
            self.volume_glide_active = false;
            self.volume_rem = 0.0;
        }

        if self.volume_glide_active {
            let dy = tip_anchor.y - self.prev_volume_y;
            self.prev_volume_y = tip_anchor.y;
            self.emit_volume_glide(dy, out);
            return;
        }

        let disp = tip_anchor - self.swipe_origin;

        // Engage continuous vertical volume glide before horizontal edges if vertical dominates.
        if vert_action == SwipeVerticalAction::Volume
            && disp.y.abs() >= PINKY_VOLUME_ENGAGE_RADIUS
            && (!horiz_enabled || disp.y.abs() > disp.x.abs())
        {
            self.volume_glide_active = true;
            self.volume_rem = 0.0;
            let engage_edge_y = self.swipe_origin.y
                + disp.y.signum() * (PINKY_VOLUME_ENGAGE_RADIUS - PINKY_VOLUME_STEP_DIST);
            let dy = tip_anchor.y - engage_edge_y;
            self.prev_volume_y = tip_anchor.y;
            self.emit_volume_glide(dy, out);
            return;
        }

        let check_horiz = horiz_enabled && (!vert_enabled || disp.x.abs() >= disp.y.abs());
        let check_vert = vert_enabled && (!horiz_enabled || disp.y.abs() > disp.x.abs());

        let box_half = self.swipe_box_half_extents();
        let shortcut = if check_horiz && disp.x.abs() >= box_half.x {
            match (horiz_action, disp.x < 0.0) {
                (SwipeHorizontalAction::VirtualDesktop, true) => Some(SystemShortcut::DesktopNext),
                (SwipeHorizontalAction::VirtualDesktop, false) => Some(SystemShortcut::DesktopPrev),
                (SwipeHorizontalAction::AltTab, true) => Some(SystemShortcut::AltTabNext),
                (SwipeHorizontalAction::AltTab, false) => Some(SystemShortcut::AltTabPrev),
                (SwipeHorizontalAction::MediaTracks, true) => Some(SystemShortcut::MediaPrev),
                (SwipeHorizontalAction::MediaTracks, false) => Some(SystemShortcut::MediaNext),
                (SwipeHorizontalAction::Disabled, _) => None,
            }
        } else if check_vert && disp.y.abs() >= box_half.y {
            match (vert_action, disp.y < 0.0) {
                (SwipeVerticalAction::Overview, true) => Some(SystemShortcut::TaskOverview),
                (SwipeVerticalAction::Overview, false) => Some(SystemShortcut::ShowDesktop),
                (SwipeVerticalAction::WindowMaxMin, true) => Some(SystemShortcut::WindowMaximize),
                (SwipeVerticalAction::WindowMaxMin, false) => {
                    Some(SystemShortcut::WindowRestoreMinimize)
                }
                (SwipeVerticalAction::Volume | SwipeVerticalAction::Disabled, _) => None,
            }
        } else {
            None
        };

        if let Some(sc) = shortcut {
            out.push(ActionEvent::Shortcut(sc));
            self.swipe_cooldown_until_s = self.now_s + SWIPE_COOLDOWN_S;
            self.exit_swipe_to_tracking(anchor, dt, pinch);
        }
    }

    fn emit_pointer_move(&mut self, anchor: Vec2, dt: f32, out: &mut ActionBatch) {
        match self.config.pointer.mode {
            PointerMode::Relative => {
                let (dx, dy) = self.ballistics.update(anchor, dt);
                self.move_history.push(MoveSample {
                    time_s: self.now_s,
                    position: anchor,
                    dx,
                    dy,
                });
                if let Some(snap) = &mut self.last_click_snap {
                    snap.since_dx = snap.since_dx.saturating_add(dx);
                    snap.since_dy = snap.since_dy.saturating_add(dy);
                }
                if dx != 0 || dy != 0 {
                    out.push(ActionEvent::MoveRelative { dx, dy });
                }
            }
            PointerMode::Absolute => {
                let mapped = self.active_zone.map(anchor);
                self.move_history.push(MoveSample {
                    time_s: self.now_s,
                    position: mapped,
                    dx: 0,
                    dy: 0,
                });
                out.push(ActionEvent::MoveAbsolute {
                    nx: mapped.x,
                    ny: mapped.y,
                });
            }
        }
    }

    fn capture_lookback(&self, freeze_anchor: Vec2) -> PendingLeftData {
        if self.config.pointer.double_click_snap_ms > 0
            && let Some(snap) = self.last_click_snap
        {
            let elapsed_ms = (self.now_s - snap.release_time_s) * 1000.0;
            if elapsed_ms <= self.config.pointer.double_click_snap_ms as f64
                && freeze_anchor.distance(snap.release_anchor) <= 0.035
            {
                return PendingLeftData {
                    start_time_s: self.now_s,
                    freeze_anchor,
                    snap_origin: Some(snap.release_anchor),
                    drift_dx: snap.since_dx.clamp(-32, 32),
                    drift_dy: snap.since_dy.clamp(-32, 32),
                    lookback_abs: snap.snap_abs,
                };
            }
        }

        let lookback_s = self.config.pointer.click_lookback_ms as f64 * 0.001;
        let window_start = self.now_s - lookback_s;

        let mut drift_dx = 0i32;
        let mut drift_dy = 0i32;
        let mut lookback_abs = None;

        for sample in self.move_history.iter() {
            if sample.time_s >= window_start {
                if lookback_abs.is_none() {
                    lookback_abs = Some(sample.position);
                }
                drift_dx = drift_dx.saturating_add(sample.dx);
                drift_dy = drift_dy.saturating_add(sample.dy);
            }
        }

        PendingLeftData {
            start_time_s: self.now_s,
            freeze_anchor,
            snap_origin: None,
            drift_dx: drift_dx.clamp(-LOOKBACK_CLAMP_PX, LOOKBACK_CLAMP_PX),
            drift_dy: drift_dy.clamp(-LOOKBACK_CLAMP_PX, LOOKBACK_CLAMP_PX),
            lookback_abs,
        }
    }

    fn emit_lookback_rewind(&self, pending: PendingLeftData, out: &mut ActionBatch) {
        match self.config.pointer.mode {
            PointerMode::Relative => {
                if pending.drift_dx != 0 || pending.drift_dy != 0 {
                    out.push(ActionEvent::MoveRelative {
                        dx: -pending.drift_dx,
                        dy: -pending.drift_dy,
                    });
                }
            }
            PointerMode::Absolute => {
                if let Some(pos) = pending.lookback_abs {
                    out.push(ActionEvent::MoveAbsolute {
                        nx: pos.x,
                        ny: pos.y,
                    });
                }
            }
        }
    }

    fn apply_scroll_inertia(&mut self, dt: f32, out: &mut ActionBatch) {
        if !self.config.gestures.scroll_inertia
            || self.inertia_vel.length() < INERTIA_MIN_UNITS_PER_S
        {
            self.stop_inertia();
            return;
        }

        let decay = 0.88_f32.powf(dt / 0.016);
        self.inertia_vel = self.inertia_vel * decay;
        if self.inertia_vel.length() < INERTIA_MIN_UNITS_PER_S {
            self.stop_inertia();
            return;
        }

        self.inertia_rem += self.inertia_vel * dt;
        let dx_hi_res = self.inertia_rem.x.round() as i32;
        let dy_hi_res = self.inertia_rem.y.round() as i32;
        self.inertia_rem.x -= dx_hi_res as f32;
        self.inertia_rem.y -= dy_hi_res as f32;

        if dx_hi_res != 0 || dy_hi_res != 0 {
            out.push(ActionEvent::Scroll {
                dx_hi_res,
                dy_hi_res,
            });
        }
    }

    fn enter_fist_clutch(&mut self) {
        self.state = GestureState::FistClutch;
        self.last_click_snap = None;
        self.reset_timers();
        self.volume_glide_active = false;
        self.prev_volume_y = 0.0;
        self.volume_rem = 0.0;
        self.ballistics.reset();
        self.move_history.clear();
        self.stop_inertia();
    }

    fn stop_inertia(&mut self) {
        self.inertia_vel = Vec2::ZERO;
        self.inertia_rem = Vec2::ZERO;
    }

    fn reset_timers(&mut self) {
        self.fist_enter_timer_s = 0.0;
        self.fist_exit_timer_s = 0.0;
        self.scroll_enter_timer_s = 0.0;
        self.scroll_exit_timer_s = 0.0;
        self.zoom_enter_timer_s = 0.0;
        self.zoom_exit_timer_s = 0.0;
        self.swipe_enter_timer_s = 0.0;
        self.pending_swipe_bank = None;
        self.swipe_exit_timer_s = 0.0;
    }

    fn is_open_palm_brake(postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        postures.iter().all(|&p| p == FingerPosture::Extended)
            || ext_ratios.iter().all(|&r| r > 1.24)
    }

    fn pointer_pose_open(ext_ratios: [f32; 4]) -> bool {
        ext_ratios
            .iter()
            .filter(|&&r| r > FIST_UNCURL_RATIO)
            .count()
            >= 2
    }

    fn middle_enter_ratio(&self) -> f32 {
        (self.config.gestures.pinch_enter_ratio - 0.02).clamp(0.10, 0.58)
    }

    fn middle_exit_ratio(&self) -> f32 {
        (self.config.gestures.pinch_exit_ratio - 0.02).clamp(0.15, 0.73)
    }

    fn effective_pinch(
        &self,
        lm: &HandLandmarks,
        ext_ratios: [f32; 4],
        raw_pinch: PinchRatios,
        action_hint: Option<ActionHint>,
    ) -> PinchRatios {
        let in_left_hold = matches!(
            self.state,
            GestureState::LeftPinchPending | GestureState::LeftDragging
        );
        let mut idx = if self.config.gestures.tilt_pinch_assist {
            lm.tilt_assisted_left_pinch_ratio_for_state(
                ext_ratios,
                raw_pinch.middle,
                self.config.gestures.pinch_enter_ratio,
                self.config.gestures.pinch_exit_ratio,
                in_left_hold,
            )
        } else {
            raw_pinch.index
        };

        let not_curled_fist = ext_ratios.iter().any(|&r| r > 0.98);
        let scroll_or_zoom_inactive = !(ext_ratios[0] > 1.15
            && ext_ratios[1] > 1.15
            && ext_ratios[2] < 1.05
            && ext_ratios[3] < 1.05);
        let secondary_safe = raw_pinch.middle >= self.middle_enter_ratio() + 0.04
            && raw_pinch.ring >= self.middle_enter_ratio() + 0.04
            && !matches!(
                self.state,
                GestureState::RightPinchPending | GestureState::MiddlePinchPending
            );
        let assist_guards_ok = not_curled_fist && scroll_or_zoom_inactive && secondary_safe;

        if let Some(profile) = &self.personal_profile
            && profile.model_backend == self.config.compute.landmark_backend
            && assist_guards_ok
            && raw_pinch.index < 0.62
        {
            let probs = profile.predict_probs(lm);
            if in_left_hold {
                if probs[1] >= 0.45 && probs[1] > probs[2] + 0.15 {
                    idx = idx.min((self.config.gestures.pinch_exit_ratio - 0.05).max(0.05));
                }
            } else if probs[1] >= 0.78 && probs[1] - probs[2] >= 0.35 && probs[1] - probs[0] >= 0.30
            {
                idx = idx.min((self.config.gestures.pinch_enter_ratio - 0.05).max(0.05));
            }
        }

        // Optional conservative left-pinch assist from HandNet's multi-task ActionHead.
        // Class 9 (`no_hand`) is ignored here so it stays neutral while presence >= 0.50.
        if self.config.gestures.use_action_head_fusion
            && let Some(hint) = action_hint.filter(ActionHint::is_valid)
            && assist_guards_ok
            && raw_pinch.index < 0.58
        {
            let p_open = hint.probs[0];
            let p_left = hint.probs[2];
            let p_right = hint.probs[3];
            if in_left_hold {
                if p_left >= 0.50 && p_left > p_right + 0.15 {
                    idx = idx.min((self.config.gestures.pinch_exit_ratio - 0.05).max(0.05));
                }
            } else if p_left >= 0.80 && p_left - p_right >= 0.35 && p_left - p_open >= 0.30 {
                idx = idx.min((self.config.gestures.pinch_enter_ratio - 0.05).max(0.05));
            }
        }

        PinchRatios {
            index: idx,
            ..raw_pinch
        }
    }

    fn arm_pinch_rearm_mask(&mut self, pinch: PinchRatios) {
        if pinch.index <= self.config.gestures.pinch_exit_ratio {
            self.pinch_rearm_mask |= PINCH_MASK_LEFT;
        }
        if pinch.middle <= self.config.gestures.pinch_exit_ratio {
            self.pinch_rearm_mask |= PINCH_MASK_RIGHT;
        }
        if pinch.ring <= self.middle_exit_ratio() {
            self.pinch_rearm_mask |= PINCH_MASK_MIDDLE;
        }
    }

    fn clear_rearmed_pinches(&mut self, pinch: PinchRatios) {
        if pinch.index > self.config.gestures.pinch_exit_ratio {
            self.pinch_rearm_mask &= !PINCH_MASK_LEFT;
        }
        if pinch.middle > self.config.gestures.pinch_exit_ratio {
            self.pinch_rearm_mask &= !PINCH_MASK_RIGHT;
        }
        if pinch.ring > self.middle_exit_ratio() {
            self.pinch_rearm_mask &= !PINCH_MASK_MIDDLE;
        }
    }

    fn dominant_pinch(&self, pinch: PinchRatios, ext_ratios: [f32; 4]) -> Option<MouseButton> {
        let mut candidates = [(0.0_f32, 0.0_f32, MouseButton::Left, 0u8); 3];
        let mut count = 0usize;

        candidates[count] = (
            pinch.index,
            self.config.gestures.pinch_enter_ratio,
            MouseButton::Left,
            PINCH_MASK_LEFT,
        );
        count += 1;

        if self.config.gestures.enable_right_click {
            candidates[count] = (
                pinch.middle,
                self.config.gestures.pinch_enter_ratio,
                MouseButton::Right,
                PINCH_MASK_RIGHT,
            );
            count += 1;
        }

        let ring_and_pinky_curled = ext_ratios[2] < 1.05 && ext_ratios[3] < 1.05;
        if self.config.gestures.enable_middle_click && !ring_and_pinky_curled {
            candidates[count] = (
                pinch.ring,
                self.middle_enter_ratio(),
                MouseButton::Middle,
                PINCH_MASK_MIDDLE,
            );
            count += 1;
        }

        let active = &mut candidates[..count];
        active.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (d_min, enter, button, mask_bit) = active[0];
        if !d_min.is_finite() || d_min >= enter {
            return None;
        }
        let dominant = if active.len() == 1 {
            true
        } else {
            let (d_second, enter_second, _, _) = active[1];
            d_second - d_min >= PINCH_DOMINANCE_MARGIN || d_second >= enter_second
        };
        if dominant && (self.pinch_rearm_mask & mask_bit) == 0 {
            Some(button)
        } else {
            None
        }
    }

    fn is_scroll_pose(
        &self,
        lm: &HandLandmarks,
        postures: [FingerPosture; 4],
        pinch: PinchRatios,
        ext_ratios: [f32; 4],
    ) -> bool {
        if !self.config.gestures.enable_scroll {
            return false;
        }
        let pose_ok = postures[0] == FingerPosture::Extended
            && postures[1] == FingerPosture::Extended
            && postures[2] == FingerPosture::Curled
            && postures[3] == FingerPosture::Curled
            && ext_ratios[2] < 1.05
            && ext_ratios[3] < 1.05;
        let forming_zoom_spread = self.config.gestures.enable_zoom
            && lm.index_middle_spread() > 0.34
            && lm.thumb_extension_ratio() > 1.08
            && pinch.index > 0.40;
        pose_ok && !forming_zoom_spread
    }

    fn is_scroll_active_pose(&self, postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        self.config.gestures.enable_scroll
            && postures[0] == FingerPosture::Extended
            && postures[1] == FingerPosture::Extended
            && postures[2] == FingerPosture::Curled
            && postures[3] == FingerPosture::Curled
            && ext_ratios[2] <= 1.10
            && ext_ratios[3] <= 1.10
    }

    fn is_strict_scroll_entry_pose(
        &self,
        lm: &HandLandmarks,
        postures: [FingerPosture; 4],
        pinch: PinchRatios,
        ext_ratios: [f32; 4],
    ) -> bool {
        self.is_scroll_pose(lm, postures, pinch, ext_ratios)
            && ext_ratios[0] > 1.22
            && ext_ratios[1] > 1.22
    }

    fn is_zoom_pose_from_scroll(
        &self,
        lm: &HandLandmarks,
        postures: [FingerPosture; 4],
        pinch: PinchRatios,
    ) -> bool {
        self.is_zoom_pose(lm, postures, pinch) && lm.index_middle_spread() > 0.38
    }

    fn is_zoom_pose(
        &self,
        lm: &HandLandmarks,
        postures: [FingerPosture; 4],
        pinch: PinchRatios,
    ) -> bool {
        if !self.config.gestures.enable_zoom {
            return false;
        }
        postures[0] == FingerPosture::Extended
            && postures[1] == FingerPosture::Extended
            && postures[2] == FingerPosture::Curled
            && postures[3] == FingerPosture::Curled
            && lm.thumb_extension_ratio() > 1.08
            && lm.thumb_index_mcp_ratio() > 0.30
            && pinch.index > 0.42
            && lm.index_middle_spread() > 0.34
    }

    fn detect_swipe_entry_bank(
        &self,
        postures: [FingerPosture; 4],
        ext_ratios: [f32; 4],
    ) -> Option<SwipeBank> {
        [SwipeBank::Pinky, SwipeBank::Index]
            .into_iter()
            .find(|&bank| {
                bank.has_enabled_axis(&self.config) && bank.matches_entry_pose(postures, ext_ratios)
            })
    }

    fn detect_swipe_active_bank(
        &self,
        postures: [FingerPosture; 4],
        ext_ratios: [f32; 4],
    ) -> Option<SwipeBank> {
        [SwipeBank::Pinky, SwipeBank::Index]
            .into_iter()
            .find(|&bank| {
                bank.has_enabled_axis(&self.config)
                    && bank.matches_active_pose(postures, ext_ratios)
            })
    }

    fn is_pinky_swipe_entry_pose(postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        let index_curled = postures[0] != FingerPosture::Extended && ext_ratios[0] < 1.05;
        let middle_curled = postures[1] != FingerPosture::Extended && ext_ratios[1] < 1.05;
        let pinky_extended = postures[3] == FingerPosture::Extended && ext_ratios[3] > 1.22;
        let ring_ok = ext_ratios[2] < 1.16
            && (postures[2] == FingerPosture::Curled || ext_ratios[3] >= ext_ratios[2] + 0.16);
        index_curled && middle_curled && ring_ok && pinky_extended
    }

    fn is_pinky_swipe_active_pose(postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        let index_curled = postures[0] != FingerPosture::Extended && ext_ratios[0] < 1.10;
        let middle_curled = postures[1] != FingerPosture::Extended && ext_ratios[1] < 1.10;
        let pinky_extended = postures[3] == FingerPosture::Extended;
        let ring_ok = ext_ratios[2] < 1.18
            && (postures[2] == FingerPosture::Curled || ext_ratios[3] >= ext_ratios[2] + 0.12);
        index_curled && middle_curled && ring_ok && pinky_extended
    }

    fn is_index_swipe_entry_pose(postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        let index_extended = postures[0] == FingerPosture::Extended && ext_ratios[0] > 1.22;
        let ring_curled = postures[2] != FingerPosture::Extended && ext_ratios[2] < 1.05;
        let pinky_curled = postures[3] != FingerPosture::Extended && ext_ratios[3] < 1.05;
        let middle_ok = postures[1] != FingerPosture::Extended
            && ext_ratios[1] < 1.14
            && (postures[1] == FingerPosture::Curled || ext_ratios[0] >= ext_ratios[1] + 0.18);
        index_extended && middle_ok && ring_curled && pinky_curled
    }

    fn is_index_swipe_active_pose(postures: [FingerPosture; 4], ext_ratios: [f32; 4]) -> bool {
        let index_extended = postures[0] == FingerPosture::Extended;
        let ring_curled = postures[2] != FingerPosture::Extended && ext_ratios[2] < 1.10;
        let pinky_curled = postures[3] != FingerPosture::Extended && ext_ratios[3] < 1.10;
        let middle_ok = postures[1] != FingerPosture::Extended
            && ext_ratios[1] < 1.16
            && (postures[1] == FingerPosture::Curled || ext_ratios[0] >= ext_ratios[1] + 0.12);
        index_extended && middle_ok && ring_curled && pinky_curled
    }
}

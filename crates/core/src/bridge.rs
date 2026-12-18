use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use crate::actions::GestureState;
use crate::config::{AppConfig, ComputeProvider, SwipeHorizontalAction, SwipeVerticalAction};
use crate::landmarks::HandLandmarks;
use crate::math::Vec2;
use crate::personal_click::PersonalClickProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuntimeStatus {
    #[default]
    Starting,
    Active,
    Standby,
    Paused,
    ModelsMissing,
    VisionError,
    CameraError,
    Stopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UinputStatus {
    Available,
    PermissionDenied,
    MissingDevice,
    #[default]
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraDescriptor {
    pub index: u32,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionLogEntry {
    pub elapsed_ms: u64,
    pub state: GestureState,
    pub summary: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LatencySample {
    pub capture_ms: f32,
    pub palm_ms: f32,
    pub landmark_ms: f32,
    pub total_ms: f32,
    pub fps: f32,
}

#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub rgb24: Vec<u8>,
    pub landmarks: Option<HandLandmarks>,
    pub state: GestureState,
    pub mirror_horizontal: bool,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TouchpadSwipeSyncStatus {
    pub supported: bool,
    pub detected_raw_value: Option<u32>,
    pub resolved_horizontal: SwipeHorizontalAction,
    pub resolved_vertical: SwipeVerticalAction,
    pub four_finger_detected_raw_value: Option<u32>,
    pub resolved_four_finger_horizontal: SwipeHorizontalAction,
    pub resolved_four_finger_vertical: SwipeVerticalAction,
    pub unsupported_note: Option<String>,
    pub detail: String,
}

impl Default for TouchpadSwipeSyncStatus {
    fn default() -> Self {
        Self {
            supported: false,
            detected_raw_value: None,
            resolved_horizontal: SwipeHorizontalAction::AltTab,
            resolved_vertical: SwipeVerticalAction::Overview,
            four_finger_detected_raw_value: None,
            resolved_four_finger_horizontal: SwipeHorizontalAction::VirtualDesktop,
            resolved_four_finger_vertical: SwipeVerticalAction::Overview,
            unsupported_note: None,
            detail: String::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySnapshot {
    pub status: RuntimeStatus,
    pub status_detail: String,
    pub tracking_mode_label: String,
    pub gesture_state: GestureState,
    pub active_provider: String,
    pub available_providers: Vec<ComputeProvider>,
    pub cameras: Vec<CameraDescriptor>,
    pub uinput_status: UinputStatus,
    pub touchpad_sync: TouchpadSwipeSyncStatus,
    pub swipe_origin: Option<Vec2>,
    pub swipe_volume_active: bool,
    pub paused: bool,
    pub sandbox_mode: bool,
    pub latency: LatencySample,
    pub latency_history_ms: Vec<f32>,
    pub action_log: Vec<ActionLogEntry>,
    pub latest_landmarks: Option<HandLandmarks>,
    pub personal_click_calibrated: bool,
    pub personal_click_accuracy: Option<f32>,
}

#[derive(Debug, Clone)]
pub enum ControlCommand {
    SetPaused(bool),
    TogglePaused,
    ApplyConfig(Box<AppConfig>),
    ApplyPersonalProfile(Option<Box<PersonalClickProfile>>),
    SetSandboxMode(bool),
    RecalibrateReset,
    RefreshCameras,
    Shutdown,
}

/// Thread-safe handle shared between `airbornesis-app` runtime threads and
/// `airbornesis-ui` without introducing crate cycles.
#[derive(Clone)]
pub struct RuntimeBridge {
    cmd_tx: mpsc::SyncSender<ControlCommand>,
    telemetry: Arc<Mutex<TelemetrySnapshot>>,
    preview: Arc<Mutex<Option<PreviewFrame>>>,
    preview_enabled: Arc<AtomicBool>,
    sandbox_mode: Arc<AtomicBool>,
}

impl RuntimeBridge {
    #[must_use]
    pub fn new(initial_telemetry: TelemetrySnapshot) -> (Self, mpsc::Receiver<ControlCommand>) {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel(32);
        let bridge = Self {
            cmd_tx,
            telemetry: Arc::new(Mutex::new(initial_telemetry)),
            preview: Arc::new(Mutex::new(None)),
            preview_enabled: Arc::new(AtomicBool::new(false)),
            sandbox_mode: Arc::new(AtomicBool::new(false)),
        };
        (bridge, cmd_rx)
    }

    pub fn send(&self, cmd: ControlCommand) -> bool {
        self.cmd_tx.try_send(cmd).is_ok()
    }

    #[must_use]
    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn update_telemetry<F: FnOnce(&mut TelemetrySnapshot)>(&self, f: F) {
        let mut guard = self.telemetry.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
    }

    pub fn set_preview_enabled(&self, enabled: bool) {
        self.preview_enabled.store(enabled, Ordering::Release);
        if !enabled {
            let mut guard = self.preview.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
    }

    #[must_use]
    pub fn is_preview_enabled(&self) -> bool {
        self.preview_enabled.load(Ordering::Acquire)
    }

    pub fn publish_preview(&self, frame: PreviewFrame) {
        if !self.is_preview_enabled() {
            return;
        }
        let mut guard = self.preview.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(frame);
    }

    #[must_use]
    pub fn take_preview(&self) -> Option<PreviewFrame> {
        let mut guard = self.preview.lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    }

    pub fn set_sandbox_flag(&self, enabled: bool) {
        self.sandbox_mode.store(enabled, Ordering::Release);
    }

    #[must_use]
    pub fn is_sandbox_mode(&self) -> bool {
        self.sandbox_mode.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_preview(seq: u64) -> PreviewFrame {
        PreviewFrame {
            width: 2,
            height: 2,
            rgb24: vec![seq as u8; 12],
            landmarks: None,
            state: GestureState::Tracking,
            mirror_horizontal: true,
            sequence: seq,
        }
    }

    #[test]
    fn preview_slot_drops_when_disabled_and_overwrites_when_enabled() {
        let (bridge, _rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        assert!(bridge.snapshot().swipe_origin.is_none());
        assert!(!bridge.is_preview_enabled());
        bridge.publish_preview(make_preview(1));
        assert!(bridge.take_preview().is_none());

        bridge.set_preview_enabled(true);
        bridge.publish_preview(make_preview(2));
        bridge.publish_preview(make_preview(3));
        assert_eq!(bridge.take_preview().map(|p| p.sequence), Some(3));
        assert!(bridge.take_preview().is_none());

        bridge.publish_preview(make_preview(4));
        bridge.set_preview_enabled(false);
        assert!(bridge.take_preview().is_none());
    }
}

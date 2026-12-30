use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::math::clamp_finite;

pub const CURRENT_CONFIG_VERSION: u32 = 1;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read or write config at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse config TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize config TOML: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("unsupported config version {0} (max supported: {CURRENT_CONFIG_VERSION})")]
    UnsupportedVersion(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ComputeProvider {
    #[default]
    Cpu,
    #[serde(rename = "directml")]
    DirectMl,
    Cuda,
    #[serde(rename = "openvino")]
    OpenVino,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LandmarkBackend {
    #[default]
    #[serde(rename = "mediapipe")]
    MediaPipe,
    HandNet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum PointerMode {
    #[default]
    Relative,
    Absolute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SwipeHorizontalAction {
    #[default]
    VirtualDesktop,
    AltTab,
    MediaTracks,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SwipeVerticalAction {
    #[default]
    Overview,
    WindowMaxMin,
    Volume,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LinuxWorkspaceShortcut {
    #[default]
    Auto,
    SuperPageUpDown,
    CtrlAltArrows,
    SuperCtrlArrows,
    SuperAltArrows,
    CtrlAltUpDown,
    SuperCtrlUpDown,
    SuperTab,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    pub start_paused: bool,
    pub start_minimized: bool,
    pub toggle_hotkey: String,
    pub show_mini_hud: bool,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            start_paused: false,
            start_minimized: false,
            toggle_hotkey: "Ctrl+Shift+Alt+A".to_string(),
            show_mini_hud: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub device_index: u32,
    pub preferred_width: u32,
    pub preferred_height: u32,
    pub preferred_fps: u32,
    pub mirror_horizontal: bool,
    pub idle_search_fps: u32,
    pub idle_timeout_ms: u32,
    /// Opt-in foreground palm size filter and lock to ignore people walking behind you.
    pub crowd_filter: bool,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            preferred_width: 640,
            preferred_height: 480,
            preferred_fps: 60,
            mirror_horizontal: true,
            idle_search_fps: 6,
            idle_timeout_ms: 1500,
            crowd_filter: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComputeConfig {
    pub provider: ComputeProvider,
    pub intra_threads: usize,
    pub landmark_backend: LandmarkBackend,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            provider: ComputeProvider::Cpu,
            intra_threads: 2,
            landmark_backend: LandmarkBackend::MediaPipe,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PointerConfig {
    pub mode: PointerMode,
    pub sensitivity: f32,
    pub acceleration: f32,
    pub smoothness: f32,
    pub predictive_lead_ms: u32,
    pub deadzone: f32,
    pub click_lookback_ms: u32,
    pub drag_hold_ms: u32,
    /// Snap quick repeat left-clicks back toward the first click target (`0` disables).
    pub double_click_snap_ms: u32,
    /// Adaptively calm sub-tremor cursor micro-jitter during stationary hover without adding sweep lag.
    pub dwell_damping: bool,
    pub active_zone: [f32; 4],
}

impl Default for PointerConfig {
    fn default() -> Self {
        Self {
            mode: PointerMode::Relative,
            sensitivity: 1.0,
            acceleration: 1.0,
            smoothness: 0.55,
            predictive_lead_ms: 15,
            deadzone: 0.0006,
            click_lookback_ms: 80,
            drag_hold_ms: 240,
            double_click_snap_ms: 420,
            dwell_damping: false,
            active_zone: [0.15, 0.15, 0.85, 0.85],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GesturesConfig {
    pub pinch_enter_ratio: f32,
    pub pinch_exit_ratio: f32,
    /// Assist tilted/foreshortened Left-Click pinches via 3D world landmarks and Index DIP/PIP contact.
    pub tilt_pinch_assist: bool,
    /// Apply gentle temporal One Euro smoothing across gesture landmarks (excluding pointer anchor).
    pub smooth_landmarks: bool,
    /// Opt-in conservative left-pinch assist from HandNet's multi-task ActionHead.
    pub use_action_head_fusion: bool,
    pub enable_right_click: bool,
    pub enable_middle_click: bool,
    pub enable_scroll: bool,
    pub scroll_speed: f32,
    pub scroll_natural: bool,
    pub scroll_axis_lock: bool,
    pub scroll_inertia: bool,
    pub enable_zoom: bool,
    pub zoom_speed: f32,
    pub enable_three_finger_swipe: bool,
    pub enable_four_finger_swipe: bool,
    pub swap_swipe_fingers: bool,
    pub sync_touchpad_swipes: bool,
    pub swipe_horizontal_action: SwipeHorizontalAction,
    pub swipe_vertical_action: SwipeVerticalAction,
    pub four_finger_swipe_horizontal_action: SwipeHorizontalAction,
    pub four_finger_swipe_vertical_action: SwipeVerticalAction,
    pub linux_workspace_shortcut: LinuxWorkspaceShortcut,
}

impl Default for GesturesConfig {
    fn default() -> Self {
        Self {
            pinch_enter_ratio: 0.28,
            pinch_exit_ratio: 0.38,
            tilt_pinch_assist: true,
            smooth_landmarks: true,
            use_action_head_fusion: false,
            enable_right_click: true,
            enable_middle_click: true,
            enable_scroll: true,
            scroll_speed: 1.0,
            scroll_natural: true,
            scroll_axis_lock: true,
            scroll_inertia: true,
            enable_zoom: true,
            zoom_speed: 1.0,
            enable_three_finger_swipe: true,
            enable_four_finger_swipe: true,
            swap_swipe_fingers: false,
            sync_touchpad_swipes: true,
            swipe_horizontal_action: SwipeHorizontalAction::AltTab,
            swipe_vertical_action: SwipeVerticalAction::Overview,
            four_finger_swipe_horizontal_action: SwipeHorizontalAction::VirtualDesktop,
            four_finger_swipe_vertical_action: SwipeVerticalAction::Overview,
            linux_workspace_shortcut: LinuxWorkspaceShortcut::Auto,
        }
    }
}

impl GesturesConfig {
    /// Returns effective 3-finger (Pinky-Up) `(horizontal, vertical)` swipe actions,
    /// applying Windows Touchpad Sync overrides when active.
    #[must_use]
    pub const fn effective_three_finger_actions(
        &self,
        sync: &crate::bridge::TouchpadSwipeSyncStatus,
    ) -> (SwipeHorizontalAction, SwipeVerticalAction) {
        if self.sync_touchpad_swipes && sync.supported {
            (sync.resolved_horizontal, sync.resolved_vertical)
        } else {
            (self.swipe_horizontal_action, self.swipe_vertical_action)
        }
    }

    /// Returns effective 4-finger `(horizontal, vertical)` swipe actions,
    /// applying Windows Touchpad Sync overrides when active.
    #[must_use]
    pub const fn effective_four_finger_actions(
        &self,
        sync: &crate::bridge::TouchpadSwipeSyncStatus,
    ) -> (SwipeHorizontalAction, SwipeVerticalAction) {
        if self.sync_touchpad_swipes && sync.supported {
            (
                sync.resolved_four_finger_horizontal,
                sync.resolved_four_finger_vertical,
            )
        } else {
            (
                self.four_finger_swipe_horizontal_action,
                self.four_finger_swipe_vertical_action,
            )
        }
    }

    const fn effective_finger_bank(
        &self,
        use_four_finger: bool,
        sync: &crate::bridge::TouchpadSwipeSyncStatus,
    ) -> (bool, SwipeHorizontalAction, SwipeVerticalAction) {
        if use_four_finger {
            let (h, v) = self.effective_four_finger_actions(sync);
            (self.enable_four_finger_swipe, h, v)
        } else {
            let (h, v) = self.effective_three_finger_actions(sync);
            (self.enable_three_finger_swipe, h, v)
        }
    }

    /// Returns `(enabled, horiz, vert)` currently bound to Pinky-Up.
    #[must_use]
    pub const fn effective_pinky_bank(
        &self,
        sync: &crate::bridge::TouchpadSwipeSyncStatus,
    ) -> (bool, SwipeHorizontalAction, SwipeVerticalAction) {
        self.effective_finger_bank(self.swap_swipe_fingers, sync)
    }

    /// Returns `(enabled, horiz, vert)` currently bound to Index-Up.
    #[must_use]
    pub const fn effective_index_bank(
        &self,
        sync: &crate::bridge::TouchpadSwipeSyncStatus,
    ) -> (bool, SwipeHorizontalAction, SwipeVerticalAction) {
        self.effective_finger_bank(!self.swap_swipe_fingers, sync)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub version: u32,
    pub general: GeneralConfig,
    pub camera: CameraConfig,
    pub compute: ComputeConfig,
    pub pointer: PointerConfig,
    pub gestures: GesturesConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            version: CURRENT_CONFIG_VERSION,
            general: GeneralConfig::default(),
            camera: CameraConfig::default(),
            compute: ComputeConfig::default(),
            pointer: PointerConfig::default(),
            gestures: GesturesConfig::default(),
        }
    }
}

impl AppConfig {
    /// Clamps and sanitizes all configuration fields to safe specification bounds.
    pub fn validate(&mut self) {
        if self.version == 0 {
            self.version = CURRENT_CONFIG_VERSION;
        }

        if self.general.toggle_hotkey.trim().is_empty() {
            self.general.toggle_hotkey = "Ctrl+Shift+Alt+A".to_string();
        }

        self.camera.preferred_width = self.camera.preferred_width.clamp(160, 3840);
        self.camera.preferred_height = self.camera.preferred_height.clamp(120, 2160);
        self.camera.preferred_fps = self.camera.preferred_fps.clamp(15, 120);
        self.camera.idle_search_fps = self.camera.idle_search_fps.clamp(3, 15);
        self.camera.idle_timeout_ms = self.camera.idle_timeout_ms.clamp(250, 10_000);

        self.compute.intra_threads = self.compute.intra_threads.clamp(1, 16);

        self.pointer.sensitivity = clamp_finite(self.pointer.sensitivity, 0.2, 3.0, 1.0);
        self.pointer.acceleration = clamp_finite(self.pointer.acceleration, 0.0, 1.0, 1.0);
        self.pointer.smoothness = clamp_finite(self.pointer.smoothness, 0.0, 1.0, 0.55);
        self.pointer.predictive_lead_ms = self.pointer.predictive_lead_ms.clamp(0, 25);
        self.pointer.deadzone = clamp_finite(self.pointer.deadzone, 0.0, 0.005, 0.0006);
        self.pointer.click_lookback_ms = self.pointer.click_lookback_ms.clamp(0, 140);
        self.pointer.drag_hold_ms = self.pointer.drag_hold_ms.clamp(100, 700);
        self.pointer.double_click_snap_ms = self.pointer.double_click_snap_ms.min(800);

        let mut x_min = clamp_finite(self.pointer.active_zone[0], 0.0, 1.0, 0.15);
        let mut y_min = clamp_finite(self.pointer.active_zone[1], 0.0, 1.0, 0.15);
        let mut x_max = clamp_finite(self.pointer.active_zone[2], 0.0, 1.0, 0.85);
        let mut y_max = clamp_finite(self.pointer.active_zone[3], 0.0, 1.0, 0.85);
        if x_max - x_min < 0.05 {
            x_min = 0.15;
            x_max = 0.85;
        }
        if y_max - y_min < 0.05 {
            y_min = 0.15;
            y_max = 0.85;
        }
        self.pointer.active_zone = [x_min, y_min, x_max, y_max];

        self.gestures.pinch_enter_ratio =
            clamp_finite(self.gestures.pinch_enter_ratio, 0.10, 0.60, 0.28);
        self.gestures.pinch_exit_ratio =
            clamp_finite(self.gestures.pinch_exit_ratio, 0.15, 0.75, 0.38);
        if self.gestures.pinch_exit_ratio < self.gestures.pinch_enter_ratio + 0.04 {
            self.gestures.pinch_exit_ratio = (self.gestures.pinch_enter_ratio + 0.04).min(0.75);
        }
        self.gestures.scroll_speed = clamp_finite(self.gestures.scroll_speed, 0.3, 3.0, 1.0);
        self.gestures.zoom_speed = clamp_finite(self.gestures.zoom_speed, 0.3, 3.0, 1.0);
    }

    #[must_use]
    pub fn validated(mut self) -> Self {
        self.validate();
        self
    }

    pub fn from_toml_str(input: &str) -> Result<Self, ConfigError> {
        let mut cfg: Self = toml::from_str(input)?;
        if cfg.version > CURRENT_CONFIG_VERSION {
            return Err(ConfigError::UnsupportedVersion(cfg.version));
        }
        cfg.validate();
        Ok(cfg)
    }

    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&raw)
    }

    pub fn load_or_default(path: &Path) -> Result<Self, ConfigError> {
        match fs::read_to_string(path) {
            Ok(raw) => Self::from_toml_str(&raw),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(source) => Err(ConfigError::Io {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    /// Resolves the sibling `personal_click.toml` path alongside `config_path`.
    #[must_use]
    pub fn personal_click_profile_path(config_path: &Path) -> std::path::PathBuf {
        let parent = config_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parent.join("personal_click.toml")
    }

    /// Writes configuration atomically via sibling temp file + sync + rename.
    pub fn save_atomic(&self, path: &Path) -> Result<(), ConfigError> {
        let validated = self.clone().validated();
        let serialized = validated.to_toml_string()?;
        write_atomic_toml(path, &serialized, "config.toml")
    }
}

pub(crate) fn write_atomic_toml(
    path: &Path,
    serialized: &str,
    default_name: &str,
) -> Result<(), ConfigError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| ConfigError::Io {
        path: parent.display().to_string(),
        source,
    })?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(default_name);
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp_path = parent.join(tmp_name);

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(serialized.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io {
            path: tmp_path.display().to_string(),
            source,
        });
    }

    if let Err(source) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io {
            path: path.display().to_string(),
            source,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "airbornesis_cfg_test_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn default_config_matches_spec_schema() {
        let cfg = AppConfig::default();
        let toml_str = cfg.to_toml_string().expect("serialize default config");
        assert!(toml_str.contains("version = 1"));
        assert!(toml_str.contains("[pointer]"));
        assert!(toml_str.contains("provider = \"cpu\""));
        let parsed = AppConfig::from_toml_str(&toml_str).expect("parse serialized config");
        assert_eq!(parsed, cfg);
        assert_eq!(parsed.version, 1);
        assert!(!parsed.general.start_minimized);
        assert_eq!(
            parsed.gestures.swipe_horizontal_action,
            SwipeHorizontalAction::AltTab
        );
        assert!(parsed.gestures.enable_four_finger_swipe);
        assert!(!parsed.gestures.swap_swipe_fingers);
        assert_eq!(
            parsed.gestures.four_finger_swipe_horizontal_action,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(
            parsed.gestures.four_finger_swipe_vertical_action,
            SwipeVerticalAction::Overview
        );
        assert!(parsed.gestures.sync_touchpad_swipes);
        assert_eq!(
            parsed.gestures.linux_workspace_shortcut,
            LinuxWorkspaceShortcut::Auto
        );
        assert_eq!(parsed.general.toggle_hotkey, "Ctrl+Shift+Alt+A");
        assert_eq!(parsed.pointer.predictive_lead_ms, 15);
        assert_eq!(parsed.pointer.drag_hold_ms, 240);
        assert!((parsed.pointer.deadzone - 0.0006).abs() < 1e-6);
        assert!(!parsed.pointer.dwell_damping);
        assert!((parsed.gestures.zoom_speed - 1.0).abs() < 1e-6);
    }

    #[test]
    fn four_finger_swipe_toml_round_trip_and_legacy_defaults() {
        let legacy_toml = r#"
version = 1

[gestures]
enable_three_finger_swipe = false
swipe_horizontal_action = "media_tracks"
swipe_vertical_action = "volume"
"#;
        let legacy_cfg = AppConfig::from_toml_str(legacy_toml)
            .expect("parse legacy config without 4-finger keys");
        assert!(!legacy_cfg.gestures.enable_three_finger_swipe);
        assert!(!legacy_cfg.gestures.swap_swipe_fingers);
        assert_eq!(
            legacy_cfg.gestures.swipe_horizontal_action,
            SwipeHorizontalAction::MediaTracks
        );
        assert!(legacy_cfg.gestures.enable_four_finger_swipe);
        assert_eq!(
            legacy_cfg.gestures.four_finger_swipe_horizontal_action,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(
            legacy_cfg.gestures.four_finger_swipe_vertical_action,
            SwipeVerticalAction::Overview
        );

        let mut cfg = AppConfig::default();
        cfg.gestures.enable_four_finger_swipe = false;
        cfg.gestures.swap_swipe_fingers = true;
        cfg.gestures.four_finger_swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
        cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::Volume;
        let serialized = cfg
            .to_toml_string()
            .expect("serialize 4-finger swipe config");
        assert!(serialized.contains("enable_four_finger_swipe = false"));
        assert!(serialized.contains("swap_swipe_fingers = true"));
        assert!(serialized.contains("four_finger_swipe_horizontal_action = \"media_tracks\""));
        assert!(serialized.contains("four_finger_swipe_vertical_action = \"volume\""));
        assert_eq!(
            AppConfig::from_toml_str(&serialized).expect("round-trip 4-finger config"),
            cfg
        );

        let sync = crate::bridge::TouchpadSwipeSyncStatus::default();
        assert_eq!(
            cfg.gestures.effective_pinky_bank(&sync),
            (
                false,
                SwipeHorizontalAction::MediaTracks,
                SwipeVerticalAction::Volume
            )
        );
        assert_eq!(
            cfg.gestures.effective_index_bank(&sync),
            (
                true,
                SwipeHorizontalAction::AltTab,
                SwipeVerticalAction::Overview
            )
        );
    }

    #[test]
    fn swipe_window_media_volume_actions_toml_round_trip() {
        let mut cfg = AppConfig::default();
        cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
        cfg.gestures.swipe_vertical_action = SwipeVerticalAction::WindowMaxMin;
        let toml_win = cfg.to_toml_string().expect("serialize media/maxmin");
        assert!(toml_win.contains("swipe_horizontal_action = \"media_tracks\""));
        assert!(toml_win.contains("swipe_vertical_action = \"window_max_min\""));
        assert_eq!(
            AppConfig::from_toml_str(&toml_win).expect("parse media/maxmin"),
            cfg
        );

        cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
        let toml_vol = cfg.to_toml_string().expect("serialize volume");
        assert!(toml_vol.contains("swipe_vertical_action = \"volume\""));
        assert_eq!(
            AppConfig::from_toml_str(&toml_vol).expect("parse volume"),
            cfg
        );
    }

    #[test]
    fn validate_clamps_out_of_range_and_nan_fields() {
        let mut cfg = AppConfig::default();
        cfg.pointer.sensitivity = 99.0;
        cfg.pointer.acceleration = -2.0;
        cfg.pointer.smoothness = f32::NAN;
        cfg.pointer.predictive_lead_ms = 200;
        cfg.pointer.deadzone = 1.0;
        cfg.pointer.click_lookback_ms = 500;
        cfg.pointer.drag_hold_ms = 10;
        cfg.pointer.active_zone = [0.9, 0.8, 0.2, 0.1];
        cfg.camera.idle_search_fps = 120;
        cfg.compute.intra_threads = 0;
        cfg.gestures.pinch_enter_ratio = 0.50;
        cfg.gestures.pinch_exit_ratio = 0.20;

        cfg.validate();

        assert!((cfg.pointer.sensitivity - 3.0).abs() < 1e-6);
        assert!((cfg.pointer.acceleration - 0.0).abs() < 1e-6);
        assert!((cfg.pointer.smoothness - 0.55).abs() < 1e-6);
        assert_eq!(cfg.pointer.predictive_lead_ms, 25);
        assert!((cfg.pointer.deadzone - 0.005).abs() < 1e-6);
        assert_eq!(cfg.pointer.click_lookback_ms, 140);
        assert_eq!(cfg.pointer.drag_hold_ms, 100);
        assert!(cfg.pointer.active_zone[2] - cfg.pointer.active_zone[0] >= 0.05);
        assert!(cfg.pointer.active_zone[3] - cfg.pointer.active_zone[1] >= 0.05);
        assert_eq!(cfg.camera.idle_search_fps, 15);
        assert_eq!(cfg.compute.intra_threads, 1);
        assert!(cfg.gestures.pinch_exit_ratio >= cfg.gestures.pinch_enter_ratio + 0.04);

        cfg.pointer.drag_hold_ms = 900;
        cfg.validate();
        assert_eq!(cfg.pointer.drag_hold_ms, 700);
    }

    #[test]
    fn atomic_save_and_load_round_trip_without_leftover_tmp() {
        let dir = temp_test_dir("roundtrip");
        let path = dir.join("nested").join("config.toml");

        let mut cfg = AppConfig::default();
        cfg.pointer.mode = PointerMode::Absolute;
        cfg.pointer.sensitivity = 1.75;
        cfg.compute.provider = ComputeProvider::DirectMl;
        cfg.save_atomic(&path).expect("save first config");

        cfg.pointer.sensitivity = 2.25;
        cfg.save_atomic(&path).expect("overwrite atomically");

        let loaded = AppConfig::load_from_path(&path).expect("load saved config");
        assert_eq!(loaded, cfg);

        let entries: Vec<_> = std::fs::read_dir(path.parent().expect("parent"))
            .expect("read dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn landmark_backend_and_action_fusion_round_trip_with_legacy_defaults() {
        let legacy_toml = r#"
version = 1

[compute]
provider = "cpu"
intra_threads = 2

[gestures]
enable_right_click = true
"#;
        let legacy = AppConfig::from_toml_str(legacy_toml).expect("parse legacy config");
        assert_eq!(legacy.compute.landmark_backend, LandmarkBackend::MediaPipe);
        assert!(!legacy.gestures.use_action_head_fusion);
        assert!(
            legacy
                .to_toml_string()
                .expect("serialize default backend")
                .contains("landmark_backend = \"mediapipe\"")
        );

        let explicit_mp = r#"
version = 1

[compute]
landmark_backend = "mediapipe"
"#;
        assert_eq!(
            AppConfig::from_toml_str(explicit_mp)
                .expect("parse explicit mediapipe")
                .compute
                .landmark_backend,
            LandmarkBackend::MediaPipe
        );

        let mut cfg = AppConfig::default();
        cfg.compute.landmark_backend = LandmarkBackend::HandNet;
        cfg.gestures.use_action_head_fusion = true;
        let encoded = cfg.to_toml_string().expect("serialize config");
        assert!(encoded.contains("landmark_backend = \"hand_net\""));
        assert!(encoded.contains("use_action_head_fusion = true"));
        assert_eq!(AppConfig::from_toml_str(&encoded).expect("parse"), cfg);
    }

    #[test]
    fn load_or_default_returns_default_when_file_missing() {
        let dir = temp_test_dir("missing");
        let path = dir.join("does_not_exist.toml");
        let loaded = AppConfig::load_or_default(&path).expect("missing file falls back to default");
        assert_eq!(loaded, AppConfig::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unsupported_future_version() {
        let err = AppConfig::from_toml_str("version = 99\n").expect_err("future version must fail");
        assert!(matches!(err, ConfigError::UnsupportedVersion(99)));
    }

    #[test]
    fn linux_workspace_shortcut_defaults_to_auto_and_round_trips() {
        let legacy = AppConfig::from_toml_str("version = 1\n[gestures]\nenable_scroll = true\n")
            .expect("legacy config without linux_workspace_shortcut");
        assert_eq!(
            legacy.gestures.linux_workspace_shortcut,
            LinuxWorkspaceShortcut::Auto
        );

        let mut cfg = AppConfig::default();
        cfg.gestures.linux_workspace_shortcut = LinuxWorkspaceShortcut::CtrlAltArrows;
        let toml_str = cfg.to_toml_string().expect("serialize");
        assert!(toml_str.contains("linux_workspace_shortcut = \"ctrl_alt_arrows\""));
        assert_eq!(
            AppConfig::from_toml_str(&toml_str).expect("round-trip"),
            cfg
        );
    }

    #[test]
    fn crowd_filter_defaults_false_and_round_trips() {
        let legacy = AppConfig::from_toml_str("version = 1\n[camera]\nmirror_horizontal = false\n")
            .expect("legacy config without crowd_filter");
        assert!(!legacy.camera.crowd_filter);

        let mut cfg = AppConfig::default();
        assert!(!cfg.camera.crowd_filter);
        cfg.camera.crowd_filter = true;
        let toml_str = cfg.to_toml_string().expect("serialize");
        assert!(toml_str.contains("crowd_filter = true"));
        assert_eq!(
            AppConfig::from_toml_str(&toml_str).expect("round-trip"),
            cfg
        );
    }

    #[test]
    fn click_and_jitter_config_defaults_and_legacy_round_trip() {
        let legacy = AppConfig::from_toml_str(
            "version = 1\n[pointer]\nsensitivity = 1.1\n[gestures]\nenable_scroll = true\n",
        )
        .expect("legacy config without new click/jitter keys");
        assert_eq!(legacy.pointer.double_click_snap_ms, 420);
        assert!(!legacy.pointer.dwell_damping);
        assert!((legacy.pointer.deadzone - 0.0006).abs() < 1e-6);
        assert!((legacy.gestures.zoom_speed - 1.0).abs() < 1e-6);
        assert!(legacy.gestures.tilt_pinch_assist);
        assert!(legacy.gestures.smooth_landmarks);

        let mut cfg = AppConfig::default();
        assert_eq!(cfg.pointer.double_click_snap_ms, 420);
        assert!(!cfg.pointer.dwell_damping);
        assert!((cfg.pointer.deadzone - 0.0006).abs() < 1e-6);
        assert!((cfg.gestures.zoom_speed - 1.0).abs() < 1e-6);
        assert!(cfg.gestures.tilt_pinch_assist);
        assert!(cfg.gestures.smooth_landmarks);

        cfg.pointer.double_click_snap_ms = 5000;
        cfg.gestures.zoom_speed = 9.0;
        cfg.validate();
        assert_eq!(cfg.pointer.double_click_snap_ms, 800);
        assert!((cfg.gestures.zoom_speed - 3.0).abs() < 1e-6);

        cfg.pointer.double_click_snap_ms = 350;
        cfg.pointer.dwell_damping = true;
        cfg.gestures.zoom_speed = 1.45;
        cfg.gestures.tilt_pinch_assist = false;
        cfg.gestures.smooth_landmarks = false;
        let toml_str = cfg.to_toml_string().expect("serialize");
        assert!(toml_str.contains("double_click_snap_ms = 350"));
        assert!(toml_str.contains("dwell_damping = true"));
        assert!(toml_str.contains("zoom_speed = 1.45"));
        assert!(toml_str.contains("tilt_pinch_assist = false"));
        assert!(toml_str.contains("smooth_landmarks = false"));
        assert_eq!(
            AppConfig::from_toml_str(&toml_str).expect("round-trip"),
            cfg
        );
    }
}

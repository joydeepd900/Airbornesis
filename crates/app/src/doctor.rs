use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use airbornesis_core::{AppConfig, ComputeProvider, LandmarkBackend};
#[cfg(any(target_os = "linux", test))]
use airbornesis_platform::PlatformError;
use airbornesis_platform::{
    CameraDeviceInfo, CameraFactory, NokhwaCameraFactory, create_input_injector, enumerate_cameras,
    parse_hotkey_spec,
};
use airbornesis_vision::{
    HAND_NET_MODEL_NAME, HANDPOSE_MODEL_NAME, PALM_MODEL_NAME, VisionPipeline, available_providers,
};
const PROBE_WARMUP_FRAMES: usize = 3;
const PROBE_WARMUP_TIMEOUT: Duration = Duration::from_millis(800);
const PROBE_SAMPLE_TARGET_FRAMES: usize = 30;
const PROBE_SAMPLE_MIN_FRAMES: usize = 8;
const PROBE_SAMPLE_DURATION: Duration = Duration::from_millis(1200);
const PROBE_SAMPLE_MIN_WINDOW: Duration = Duration::from_millis(450);
const PROBE_HARD_TIMEOUT: Duration = Duration::from_secs(5);
const MIN_HEALTHY_FPS: f32 = 24.0;
const MIN_USABLE_FPS: f32 = 15.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

impl CheckStatus {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorCheck {
    pub name: &'static str,
    pub status: CheckStatus,
    pub summary: String,
    pub details: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorReport {
    pub header_lines: Vec<String>,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    #[must_use]
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut pass = 0usize;
        let mut warn = 0usize;
        let mut fail = 0usize;
        for c in &self.checks {
            match c.status {
                CheckStatus::Pass => pass += 1,
                CheckStatus::Warn => warn += 1,
                CheckStatus::Fail => fail += 1,
            }
        }
        (pass, warn, fail)
    }

    pub fn exit_code(&self) -> ExitCode {
        let (_, _, fail) = self.counts();
        if fail == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }
    }

    #[must_use]
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        for line in &self.header_lines {
            let _ = writeln!(out, "{line}");
        }
        out.push('\n');
        for check in &self.checks {
            let _ = writeln!(
                out,
                "[{}] {}: {}",
                check.status.tag(),
                check.name,
                check.summary
            );
            for detail in &check.details {
                let _ = writeln!(out, "       {detail}");
            }
        }
        let (pass, warn, fail) = self.counts();
        let _ = writeln!(
            out,
            "\nSummary: {pass} passed, {warn} warnings, {fail} failed"
        );
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraFpsProbeResult {
    pub width: u32,
    pub height: u32,
    pub frames_sampled: usize,
    pub elapsed: Duration,
    pub measured_fps: f32,
    pub avg_frame_ms: f32,
    pub max_frame_ms: f32,
    pub transient_errors: u32,
}

pub fn run_doctor(config_path: &Path, models_dir: &Path) -> ExitCode {
    let report = collect_doctor_report(config_path, models_dir);
    print!("{}", report.format_text());
    report.exit_code()
}

#[must_use]
pub fn collect_doctor_report(config_path: &Path, models_dir: &Path) -> DoctorReport {
    let mut header_lines = vec![
        format!(
            "Airbornesis Doctor v{} ({}/{})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        ),
        format!("Config path: {}", config_path.display()),
        format!("Models dir : {}", models_dir.display()),
    ];
    if cfg!(feature = "embed-models") {
        header_lines.push("Embedded models: enabled (`embed-models`)".to_string());
    }

    let mut checks = Vec::new();
    let (config, config_check) = check_config(config_path);
    checks.push(config_check);
    checks.push(check_hotkey(&config));
    checks.extend(check_vision_and_providers(models_dir, &config));
    checks.push(check_camera_fps(
        &config,
        enumerate_cameras,
        |idx, w, h, fps| {
            probe_camera_with_watchdog(
                || Box::new(NokhwaCameraFactory),
                idx,
                w,
                h,
                fps,
                PROBE_HARD_TIMEOUT,
            )
        },
    ));
    checks.extend(check_platform_input_and_desktop(&config));

    DoctorReport {
        header_lines,
        checks,
    }
}

fn check_config(config_path: &Path) -> (AppConfig, DoctorCheck) {
    if !config_path.exists() {
        return (
            AppConfig::default(),
            DoctorCheck {
                name: "Config",
                status: CheckStatus::Pass,
                summary: "No config.toml yet (using validated defaults)".to_string(),
                details: vec![format!("Will save to {}", config_path.display())],
            },
        );
    }

    match AppConfig::load_from_path(config_path) {
        Ok(cfg) => (
            cfg.clone(),
            DoctorCheck {
                name: "Config",
                status: CheckStatus::Pass,
                summary: format!(
                    "Loaded cleanly (pointer={:?}, camera=#{}, provider={:?}, backend={:?})",
                    cfg.pointer.mode,
                    cfg.camera.device_index,
                    cfg.compute.provider,
                    cfg.compute.landmark_backend
                ),
                details: Vec::new(),
            },
        ),
        Err(err) => (
            AppConfig::default(),
            DoctorCheck {
                name: "Config",
                status: CheckStatus::Fail,
                summary: format!("Failed to parse {}: {err}", config_path.display()),
                details: vec![
                    "Fix or remove the invalid config.toml file so defaults can apply cleanly."
                        .to_string(),
                ],
            },
        ),
    }
}

fn check_hotkey(config: &AppConfig) -> DoctorCheck {
    match parse_hotkey_spec(&config.general.toggle_hotkey) {
        Ok(_) => {
            let mut details = Vec::new();
            if cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some() {
                details.push(
                    "Wayland note: global pause hotkeys are managed by your compositor or the tray menu."
                        .to_string(),
                );
            }
            DoctorCheck {
                name: "Hotkey",
                status: CheckStatus::Pass,
                summary: format!("Valid shortcut '{}'", config.general.toggle_hotkey),
                details,
            }
        }
        Err(err) => DoctorCheck {
            name: "Hotkey",
            status: CheckStatus::Warn,
            summary: format!(
                "Invalid toggle_hotkey '{}': {err}",
                config.general.toggle_hotkey
            ),
            details: vec![
                "Update [general].toggle_hotkey in config.toml (default: Ctrl+Shift+Alt+A)."
                    .to_string(),
            ],
        },
    }
}

fn check_vision_and_providers(models_dir: &Path, config: &AppConfig) -> Vec<DoctorCheck> {
    let palm_path = models_dir.join(PALM_MODEL_NAME);
    let handpose_path = models_dir.join(HANDPOSE_MODEL_NAME);
    let hand_net_path = models_dir.join(HAND_NET_MODEL_NAME);
    let palm_disk_present = palm_path.is_file();
    let handpose_disk_present = handpose_path.is_file();
    let hand_net_present = hand_net_path.is_file();
    let embedded = cfg!(feature = "embed-models");
    let hand_net_embedded = cfg!(feature = "embed-handnet");
    let mp_ready = (palm_disk_present && handpose_disk_present) || embedded;

    let providers = available_providers();
    let provider_names: Vec<&str> = providers
        .iter()
        .map(|p| match p {
            ComputeProvider::Cpu => "CPU",
            ComputeProvider::DirectMl => "DirectML",
            ComputeProvider::Cuda => "CUDA",
            ComputeProvider::OpenVino => "OpenVINO",
        })
        .collect();

    let mut checks = Vec::new();
    let palm_kb = std::fs::metadata(&palm_path)
        .map(|m| m.len() / 1024)
        .unwrap_or(0);

    let source_desc = match config.compute.landmark_backend {
        LandmarkBackend::MediaPipe => {
            if !palm_disk_present && !embedded || !handpose_disk_present && !embedded {
                checks.push(DoctorCheck {
                    name: "ONNX Models",
                    status: CheckStatus::Fail,
                    summary: format!("Missing ONNX models in {}", models_dir.display()),
                    details: vec![
                        format!("Expected: {PALM_MODEL_NAME} and {HANDPOSE_MODEL_NAME}"),
                        "Run `bash assets/models/download_models.sh` (Linux) or `powershell -ExecutionPolicy Bypass -File assets/models/download_models.ps1` (Windows)."
                            .to_string(),
                    ],
                });
                checks.push(check_directml_only(&providers, None));
                return checks;
            }
            if palm_disk_present && handpose_disk_present {
                let hand_kb = std::fs::metadata(&handpose_path)
                    .map(|m| m.len() / 1024)
                    .unwrap_or(0);
                format!(
                    "MediaPipe disk models ready ({PALM_MODEL_NAME} {palm_kb} KiB, {HANDPOSE_MODEL_NAME} {hand_kb} KiB)"
                )
            } else {
                "Using embedded MediaPipe FP32 ONNX models (`embed-models`)".to_string()
            }
        }
        LandmarkBackend::HandNet => {
            if (!hand_net_present && !hand_net_embedded) || (!palm_disk_present && !embedded) {
                let mut details = vec![format!(
                    "Expected Stage 1 ({PALM_MODEL_NAME}) and Stage 2 ({HAND_NET_MODEL_NAME}) in {}",
                    models_dir.display()
                )];
                if mp_ready {
                    details.push(
                        "MediaPipe fallback models are intact; switch `[compute] landmark_backend = \"mediapipe\"` in config.toml if needed."
                            .to_string(),
                    );
                }
                checks.push(DoctorCheck {
                    name: "ONNX Models",
                    status: CheckStatus::Fail,
                    summary: format!("Missing HandNet model in {}", models_dir.display()),
                    details,
                });
                checks.push(check_directml_only(&providers, None));
                return checks;
            }
            let hn_label = if hand_net_present {
                let hn_kb = std::fs::metadata(&hand_net_path)
                    .map(|m| m.len() / 1024)
                    .unwrap_or(0);
                format!("{HAND_NET_MODEL_NAME} {hn_kb} KiB")
            } else {
                "embedded HandNet (`embed-handnet`)".to_string()
            };
            let palm_label = if palm_disk_present {
                format!("{PALM_MODEL_NAME} {palm_kb} KiB")
            } else {
                "embedded palm detector".to_string()
            };
            format!("HandNet ready ({palm_label}, {hn_label})")
        }
    };

    match VisionPipeline::load_from_dir(models_dir, config) {
        Ok(mut pipeline) => {
            let active_provider = pipeline.active_provider_name().to_string();
            let dummy_rgb = vec![0u8; 160 * 120 * 3];
            let t0 = Instant::now();
            match pipeline.process_rgb24(&dummy_rgb, 160, 120, config) {
                Ok(_) => {
                    let warmup_ms = t0.elapsed().as_secs_f32() * 1000.0;
                    let fallback = active_provider.contains("fallback");
                    let mut details = vec![format!(
                        "Available providers: {} (configured: {:?}, threads={})",
                        provider_names.join(", "),
                        config.compute.provider,
                        config.compute.intra_threads
                    )];
                    match config.compute.landmark_backend {
                        LandmarkBackend::MediaPipe => {
                            if hand_net_present || hand_net_embedded {
                                details.push(format!(
                                    "Optional HandNet model ready ({HAND_NET_MODEL_NAME}); enable via `[compute] landmark_backend = \"hand_net\"`."
                                ));
                            }
                        }
                        LandmarkBackend::HandNet => {
                            details.push(format!(
                                "Backend: hand_net (action_head_fusion={}, MediaPipe fallback ready={mp_ready})",
                                config.gestures.use_action_head_fusion
                            ));
                        }
                    }
                    checks.push(DoctorCheck {
                        name: "ONNX Models",
                        status: if fallback {
                            CheckStatus::Warn
                        } else {
                            CheckStatus::Pass
                        },
                        summary: format!(
                            "{source_desc}; active EP={active_provider}, warmup={warmup_ms:.1} ms"
                        ),
                        details,
                    });
                }
                Err(err) => {
                    checks.push(DoctorCheck {
                        name: "ONNX Models",
                        status: CheckStatus::Fail,
                        summary: format!(
                            "ONNX sessions loaded ({active_provider}), but inference failed: {err}"
                        ),
                        details: Vec::new(),
                    });
                }
            }

            checks.push(check_directml_with_pipeline(
                &providers,
                models_dir,
                config,
                &mut pipeline,
                &active_provider,
            ));
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "ONNX Models",
                status: CheckStatus::Fail,
                summary: format!("Failed to initialize ONNX vision pipeline: {err}"),
                details: vec![source_desc],
            });
            checks.push(check_directml_only(&providers, None));
        }
    }

    checks
}

fn check_directml_with_pipeline(
    providers: &[ComputeProvider],
    models_dir: &Path,
    config: &AppConfig,
    pipeline: &mut VisionPipeline,
    initial_active_provider: &str,
) -> DoctorCheck {
    #[cfg(target_os = "windows")]
    {
        if !providers.contains(&ComputeProvider::DirectMl) {
            return check_directml_only(providers, None);
        }
        if initial_active_provider == "DirectML" {
            return DoctorCheck {
                name: "DirectML",
                status: CheckStatus::Pass,
                summary: "DirectML GPU acceleration is active and verified".to_string(),
                details: Vec::new(),
            };
        }
        let mut dml_cfg = config.clone();
        dml_cfg.compute.provider = ComputeProvider::DirectMl;
        let result = match pipeline.reload_from_dir(models_dir, &dml_cfg) {
            Ok(()) => Some(pipeline.active_provider_name().to_string()),
            Err(_) => None,
        };
        check_directml_only(providers, result.as_deref())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (models_dir, config, pipeline, initial_active_provider);
        check_directml_only(providers, None)
    }
}

fn check_directml_only(providers: &[ComputeProvider], verified_ep: Option<&str>) -> DoctorCheck {
    #[cfg(target_os = "windows")]
    {
        if !providers.contains(&ComputeProvider::DirectMl) {
            return DoctorCheck {
                name: "DirectML",
                status: CheckStatus::Warn,
                summary: "DirectML unavailable (CPU execution will be used)".to_string(),
                details: vec![
                    "Ensure Windows 11 DirectX 12 GPU drivers and directml.dll are available if you want GPU execution."
                        .to_string(),
                ],
            };
        }
        match verified_ep {
            Some("DirectML") => DoctorCheck {
                name: "DirectML",
                status: CheckStatus::Pass,
                summary: "DirectML available and session initialization verified".to_string(),
                details: vec![
                    "Enable `compute.provider = \"directml\"` or select DirectML in Camera tab if desired."
                        .to_string(),
                ],
            },
            Some(other) => DoctorCheck {
                name: "DirectML",
                status: CheckStatus::Warn,
                summary: format!("DirectML detected, but session fell back to {other}"),
                details: vec![
                    "CPU provider works reliably; check GPU driver/DirectML support before switching."
                        .to_string(),
                ],
            },
            None => DoctorCheck {
                name: "DirectML",
                status: CheckStatus::Pass,
                summary: "DirectML execution provider reported available by ONNX Runtime".to_string(),
                details: Vec::new(),
            },
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (providers, verified_ep);
        DoctorCheck {
            name: "DirectML",
            status: CheckStatus::Pass,
            summary: "Not applicable on Linux (CPU / optional CUDA or OpenVINO)".to_string(),
            details: Vec::new(),
        }
    }
}

fn check_camera_fps<F, P>(config: &AppConfig, enumerate_fn: F, probe_fn: P) -> DoctorCheck
where
    F: FnOnce() -> Vec<CameraDeviceInfo>,
    P: FnOnce(u32, u32, u32, u32) -> Result<CameraFpsProbeResult, String>,
{
    let cameras = enumerate_fn();
    if cameras.is_empty() {
        let mut details = vec![format!(
            "Configured device_index: {} ({}x{} @ {} FPS)",
            config.camera.device_index,
            config.camera.preferred_width,
            config.camera.preferred_height,
            config.camera.preferred_fps
        )];
        if cfg!(target_os = "linux") {
            details.push(
                "On Linux, verify webcam connection, `/dev/video*` permissions, and `video` group membership."
                    .to_string(),
            );
        } else {
            details.push(
                "On Windows, check USB connection and Windows Settings -> Privacy & security -> Camera."
                    .to_string(),
            );
        }
        return DoctorCheck {
            name: "Webcam",
            status: CheckStatus::Fail,
            summary: "No webcam devices detected".to_string(),
            details,
        };
    }

    let mut sorted_cameras = cameras;
    sorted_cameras.sort_by_key(|c| c.index);
    let details: Vec<String> = sorted_cameras
        .iter()
        .map(|c| {
            let marker = if c.index == config.camera.device_index {
                "*"
            } else {
                " "
            };
            if c.description.is_empty() {
                format!("{marker} #{} {}", c.index, c.name)
            } else {
                format!("{marker} #{} {} ({})", c.index, c.name, c.description)
            }
        })
        .collect();

    let cam_cfg = config.camera.clone();
    let probe_res = probe_fn(
        cam_cfg.device_index,
        cam_cfg.preferred_width,
        cam_cfg.preferred_height,
        cam_cfg.preferred_fps,
    );

    match probe_res {
        Ok(probe) => classify_camera_probe(&cam_cfg, &probe, details),
        Err(err) => {
            let mut details = details;
            details.push(format!("Probe error: {err}"));
            DoctorCheck {
                name: "Webcam",
                status: CheckStatus::Fail,
                summary: format!(
                    "Failed to stream from camera #{}: {err}",
                    config.camera.device_index
                ),
                details,
            }
        }
    }
}

fn classify_camera_probe(
    cam_cfg: &airbornesis_core::CameraConfig,
    probe: &CameraFpsProbeResult,
    mut details: Vec<String>,
) -> DoctorCheck {
    details.push(format!(
        "Measured {} frames in {:.2}s ({}x{}, avg={:.1} ms, max={:.1} ms, transient_err={})",
        probe.frames_sampled,
        probe.elapsed.as_secs_f32(),
        probe.width,
        probe.height,
        probe.avg_frame_ms,
        probe.max_frame_ms,
        probe.transient_errors
    ));

    if probe.measured_fps >= MIN_HEALTHY_FPS {
        DoctorCheck {
            name: "Webcam",
            status: CheckStatus::Pass,
            summary: format!(
                "Camera #{} streaming {}x{} @ {:.1} FPS (requested {} FPS)",
                cam_cfg.device_index,
                probe.width,
                probe.height,
                probe.measured_fps,
                cam_cfg.preferred_fps
            ),
            details,
        }
    } else if probe.measured_fps >= MIN_USABLE_FPS {
        details.push(
            "Tip: brighten front lighting or disable camera low-light auto-exposure to reach 30–60 FPS."
                .to_string(),
        );
        DoctorCheck {
            name: "Webcam",
            status: CheckStatus::Warn,
            summary: format!(
                "Camera #{} streaming at low {:.1} FPS ({}x{}, requested {} FPS)",
                cam_cfg.device_index,
                probe.measured_fps,
                probe.width,
                probe.height,
                cam_cfg.preferred_fps
            ),
            details,
        }
    } else {
        DoctorCheck {
            name: "Webcam",
            status: CheckStatus::Fail,
            summary: format!(
                "Camera #{} FPS too low for reliable tracking ({:.1} FPS, {}x{})",
                cam_cfg.device_index, probe.measured_fps, probe.width, probe.height
            ),
            details,
        }
    }
}

fn probe_camera_inline(
    camera_factory: &dyn CameraFactory,
    device_index: u32,
    width: u32,
    height: u32,
    fps: u32,
    hard_timeout: Duration,
) -> Result<CameraFpsProbeResult, String> {
    let mut source = camera_factory.create();
    source
        .start(device_index, width, height, fps)
        .map_err(|e| e.to_string())?;

    let overall_start = Instant::now();
    let mut warmup_ok = 0usize;
    let mut transient_errors = 0u32;

    while warmup_ok < PROBE_WARMUP_FRAMES
        && overall_start.elapsed() < PROBE_WARMUP_TIMEOUT
        && overall_start.elapsed() < hard_timeout
    {
        match source.next_frame() {
            Ok(_) => warmup_ok += 1,
            Err(err) => {
                transient_errors = transient_errors.saturating_add(1);
                if transient_errors > 3 {
                    source.stop();
                    return Err(format!("camera capture failed during warmup: {err}"));
                }
            }
        }
    }

    let sample_start = Instant::now();
    let mut last_tick = sample_start;
    let mut frames_sampled = 0usize;
    let mut last_dims = (0u32, 0u32);
    let mut max_frame_ms = 0.0_f32;
    let mut consecutive_errs = 0u32;

    while frames_sampled < PROBE_SAMPLE_TARGET_FRAMES && overall_start.elapsed() < hard_timeout {
        if sample_start.elapsed() >= PROBE_SAMPLE_DURATION
            && frames_sampled >= PROBE_SAMPLE_MIN_FRAMES
        {
            break;
        }
        if sample_start.elapsed() >= PROBE_SAMPLE_MIN_WINDOW && frames_sampled >= 15 {
            break;
        }

        match source.next_frame() {
            Ok(frame) => {
                let now = Instant::now();
                let dt_ms = now.duration_since(last_tick).as_secs_f32() * 1000.0;
                last_tick = now;
                if frames_sampled > 0 {
                    max_frame_ms = max_frame_ms.max(dt_ms);
                }
                last_dims = (frame.width, frame.height);
                frames_sampled += 1;
                consecutive_errs = 0;
            }
            Err(err) => {
                transient_errors = transient_errors.saturating_add(1);
                consecutive_errs = consecutive_errs.saturating_add(1);
                if consecutive_errs >= 3 {
                    source.stop();
                    return Err(format!("camera capture interrupted: {err}"));
                }
            }
        }
    }

    source.stop();
    let elapsed = sample_start.elapsed();
    if frames_sampled == 0 {
        return Err("camera yielded 0 frames before probe timeout".to_string());
    }

    let secs = elapsed.as_secs_f32().max(1e-4);
    let measured_fps = frames_sampled as f32 / secs;
    let avg_frame_ms = (secs * 1000.0) / frames_sampled as f32;

    Ok(CameraFpsProbeResult {
        width: last_dims.0,
        height: last_dims.1,
        frames_sampled,
        elapsed,
        measured_fps,
        avg_frame_ms,
        max_frame_ms: max_frame_ms.max(avg_frame_ms),
        transient_errors,
    })
}

/// Runs the camera probe inside a worker thread with a wall-clock timeout guard so a
/// stalled OS driver cannot hang `--doctor`.
fn probe_camera_with_watchdog<F>(
    make_factory: F,
    device_index: u32,
    width: u32,
    height: u32,
    fps: u32,
    hard_timeout: Duration,
) -> Result<CameraFpsProbeResult, String>
where
    F: FnOnce() -> Box<dyn CameraFactory> + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    let _ = std::thread::Builder::new()
        .name("airbornesis-doctor-cam".to_string())
        .spawn(move || {
            let factory = make_factory();
            let res =
                probe_camera_inline(&*factory, device_index, width, height, fps, hard_timeout);
            let _ = tx.send(res);
        });
    match rx.recv_timeout(hard_timeout + Duration::from_millis(500)) {
        Ok(res) => res,
        Err(_) => Err(format!(
            "camera probe timed out after {:.1}s",
            hard_timeout.as_secs_f32()
        )),
    }
}

fn check_platform_input_and_desktop(config: &AppConfig) -> Vec<DoctorCheck> {
    #[cfg(target_os = "linux")]
    {
        use airbornesis_platform::{
            LinuxDesktopEnv, UinputHealth, detect_linux_desktop_env,
            linux_workspace_shortcut_keys_label, probe_uinput_diagnostics,
            resolve_linux_workspace_shortcut,
        };

        let mut checks = Vec::new();
        let diag = probe_uinput_diagnostics();
        let mut details = Vec::new();

        match (
            diag.health,
            diag.user_in_input_etc_group,
            diag.process_has_input_gid,
        ) {
            (UinputHealth::Available, Some(true), _) => {
                details.push(format!(
                    "Group membership: user '{}' is in `input` group.",
                    diag.username.as_deref().unwrap_or("current user")
                ));
            }
            (_, Some(true), Some(true)) => {
                details.push("Group membership: user is active in `input` group.".to_string());
            }
            (_, Some(true), Some(false)) => {
                details.push(format!(
                    "Group membership: user '{}' is in `input` in /etc/group, but current session lacks that group — log out and back in (or reboot).",
                    diag.username.as_deref().unwrap_or("current user")
                ));
            }
            (_, Some(false), _) => {
                details.push(format!(
                    "Group membership: user '{}' is NOT in `input` group (run: sudo usermod -aG input \"$USER\").",
                    diag.username.as_deref().unwrap_or("current user")
                ));
            }
            _ => {}
        }
        details.push(format!(
            "udev rule (/etc/udev/rules.d/99-airbornesis-uinput.rules): {}",
            if diag.udev_rule_present {
                "present"
            } else {
                "not found"
            }
        ));

        let uinput_check = match diag.health {
            UinputHealth::Available => match create_input_injector() {
                Ok(_inj) => DoctorCheck {
                    name: "/dev/uinput",
                    status: CheckStatus::Pass,
                    summary: "Writable and virtual input device creation succeeded".to_string(),
                    details,
                },
                Err(err) => {
                    details.push(format!("Device creation error: {err}"));
                    DoctorCheck {
                        name: "/dev/uinput",
                        status: CheckStatus::Fail,
                        summary: format!(
                            "/dev/uinput opened, but VirtualDevice init failed: {err}"
                        ),
                        details,
                    }
                }
            },
            UinputHealth::PermissionDenied => {
                details.push(PlatformError::UinputPermissionDenied.to_string());
                DoctorCheck {
                    name: "/dev/uinput",
                    status: CheckStatus::Fail,
                    summary: "Permission denied opening /dev/uinput".to_string(),
                    details,
                }
            }
            UinputHealth::MissingDevice => {
                details.push("Load kernel module once: `sudo modprobe uinput`".to_string());
                details.push(PlatformError::UinputPermissionDenied.to_string());
                DoctorCheck {
                    name: "/dev/uinput",
                    status: CheckStatus::Fail,
                    summary: "/dev/uinput device missing".to_string(),
                    details,
                }
            }
            UinputHealth::NotApplicable => DoctorCheck {
                name: "/dev/uinput",
                status: CheckStatus::Pass,
                summary: "Not applicable".to_string(),
                details,
            },
        };
        checks.push(uinput_check);

        // Desktop environment & workspace switching check.
        let desktop = detect_linux_desktop_env();
        let resolved =
            resolve_linux_workspace_shortcut(config.gestures.linux_workspace_shortcut, desktop);
        let keys_label = linux_workspace_shortcut_keys_label(resolved);
        let session_type = std::env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "unknown".into());
        let mut de_details = vec![format!(
            "Workspace preset: {:?} (4F/3F Horizontal Virtual Desktops)",
            config.gestures.linux_workspace_shortcut
        )];
        let mut de_status = CheckStatus::Pass;
        let mut de_summary = format!(
            "{} ({}) · Workspace keys: {}",
            desktop.label(),
            session_type,
            keys_label
        );

        if desktop == LinuxDesktopEnv::Gnome
            && let Some(gnome_bindings) = read_gnome_gsettings(
                "org.gnome.desktop.wm.keybindings",
                "switch-to-workspace-right",
            )
        {
            let expected_token = match resolved {
                airbornesis_core::LinuxWorkspaceShortcut::Auto
                | airbornesis_core::LinuxWorkspaceShortcut::CtrlAltArrows => "<Control><Alt>Right",
                airbornesis_core::LinuxWorkspaceShortcut::SuperPageUpDown => "<Super>Page_Down",
                airbornesis_core::LinuxWorkspaceShortcut::SuperAltArrows => "<Super><Alt>Right",
                airbornesis_core::LinuxWorkspaceShortcut::SuperCtrlArrows => {
                    "<Super><Control>Right"
                }
                _ => "",
            };
            if !expected_token.is_empty() && !gnome_bindings.contains(expected_token) {
                de_status = CheckStatus::Warn;
                de_summary = format!(
                    "GNOME workspace keybinding mismatch: Airbornesis emits {keys_label}, GNOME has {gnome_bindings}"
                );
                de_details.push(
                    "Choose a matching preset in Gestures -> Linux Workspace Keys or [gestures].linux_workspace_shortcut."
                        .to_string(),
                );
            } else {
                de_details.push(format!("GNOME switch-to-workspace-right: {gnome_bindings}"));
            }
            if let Some(cycle_bindings) =
                read_gnome_gsettings("org.gnome.desktop.wm.keybindings", "cycle-windows")
            {
                de_details.push(format!(
                    "GNOME 3F window switcher (current workspace): Alt+Escape -> {cycle_bindings}"
                ));
            }
        } else if desktop == LinuxDesktopEnv::Kde {
            de_details.push(
                "KDE Plasma note: ensure System Settings -> Shortcuts -> KWin -> 'Switch One Desktop to Left/Right' is bound to match (e.g. Ctrl+Alt+Left/Right)."
                    .to_string(),
            );
        }

        checks.push(DoctorCheck {
            name: "Linux Desktop",
            status: de_status,
            summary: de_summary,
            details: de_details,
        });

        checks
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = config;
        let mut checks = Vec::new();
        match create_input_injector() {
            Ok(_) => checks.push(DoctorCheck {
                name: "OS Input",
                status: CheckStatus::Pass,
                summary: "Win32 SendInput injector ready".to_string(),
                details: Vec::new(),
            }),
            Err(err) => checks.push(DoctorCheck {
                name: "OS Input",
                status: CheckStatus::Fail,
                summary: format!("OS input injector failed: {err}"),
                details: Vec::new(),
            }),
        }
        let sync = airbornesis_platform::read_touchpad_swipe_setting();
        checks.push(DoctorCheck {
            name: "Touchpad Sync",
            status: CheckStatus::Pass,
            summary: if sync.detail.is_empty() {
                format!("Supported={}", sync.supported)
            } else {
                sync.detail
            },
            details: sync.unsupported_note.into_iter().collect(),
        });
        checks
    }
}

#[cfg(target_os = "linux")]
fn read_gnome_gsettings(schema: &str, key: &str) -> Option<String> {
    let output = std::process::Command::new("gsettings")
        .args(["get", schema, key])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use airbornesis_platform::{CameraSource, RawFrame};

    struct MockDoctorCamera {
        running: bool,
        seq: u64,
        frame_delay: Duration,
        fail_first_frames: usize,
        fail_start: bool,
    }

    impl CameraSource for MockDoctorCamera {
        fn start(&mut self, _: u32, _: u32, _: u32, _: u32) -> Result<(), PlatformError> {
            if self.fail_start {
                return Err(PlatformError::CameraOpen("device busy".into()));
            }
            self.running = true;
            Ok(())
        }

        fn next_frame(&mut self) -> Result<RawFrame, PlatformError> {
            if self.fail_first_frames > 0 {
                self.fail_first_frames -= 1;
                return Err(PlatformError::CameraCapture("initial corrupt jpeg".into()));
            }
            std::thread::sleep(self.frame_delay);
            self.seq += 1;
            Ok(RawFrame {
                width: 640,
                height: 480,
                rgb24: vec![0; 16],
                captured_at: Instant::now(),
                sequence: self.seq,
            })
        }

        fn stop(&mut self) {
            self.running = false;
        }

        fn is_running(&self) -> bool {
            self.running
        }
    }

    struct MockDoctorCamFactory {
        frame_delay: Duration,
        fail_first_frames: usize,
        fail_start: bool,
    }

    impl CameraFactory for MockDoctorCamFactory {
        fn create(&self) -> Box<dyn CameraSource> {
            Box::new(MockDoctorCamera {
                running: false,
                seq: 0,
                frame_delay: self.frame_delay,
                fail_first_frames: self.fail_first_frames,
                fail_start: self.fail_start,
            })
        }
    }

    #[test]
    fn doctor_report_counts_and_exit_code_reflect_failures() {
        let report_ok = DoctorReport {
            header_lines: vec!["Airbornesis Doctor".to_string()],
            checks: vec![
                DoctorCheck {
                    name: "Config",
                    status: CheckStatus::Pass,
                    summary: "OK".to_string(),
                    details: Vec::new(),
                },
                DoctorCheck {
                    name: "DirectML",
                    status: CheckStatus::Warn,
                    summary: "Fallback".to_string(),
                    details: Vec::new(),
                },
            ],
        };
        assert_eq!(report_ok.counts(), (1, 1, 0));
        assert_eq!(report_ok.exit_code(), ExitCode::SUCCESS);
        let formatted = report_ok.format_text();
        assert!(formatted.contains("[PASS] Config: OK"));
        assert!(formatted.contains("[WARN] DirectML: Fallback"));
        assert!(formatted.contains("Summary: 1 passed, 1 warnings, 0 failed"));

        let report_fail = DoctorReport {
            header_lines: Vec::new(),
            checks: vec![DoctorCheck {
                name: "Webcam",
                status: CheckStatus::Fail,
                summary: "Missing".to_string(),
                details: Vec::new(),
            }],
        };
        assert_eq!(report_fail.counts(), (0, 0, 1));
        assert_eq!(report_fail.exit_code(), ExitCode::from(1));
    }

    #[test]
    fn doctor_camera_probe_handles_missing_camera_and_healthy_fps() {
        let cfg = AppConfig::default();
        let no_cam = check_camera_fps(&cfg, Vec::new, |idx, w, h, fps| {
            probe_camera_inline(
                &MockDoctorCamFactory {
                    frame_delay: Duration::from_millis(5),
                    fail_first_frames: 0,
                    fail_start: false,
                },
                idx,
                w,
                h,
                fps,
                PROBE_HARD_TIMEOUT,
            )
        });
        assert_eq!(no_cam.status, CheckStatus::Fail);
        assert!(no_cam.summary.contains("No webcam devices detected"));

        let healthy = check_camera_fps(
            &cfg,
            || {
                vec![CameraDeviceInfo {
                    index: 0,
                    name: "Test UVC Cam".to_string(),
                    description: "USB".to_string(),
                }]
            },
            |idx, w, h, fps| {
                probe_camera_inline(
                    &MockDoctorCamFactory {
                        frame_delay: Duration::from_millis(5),
                        fail_first_frames: 1,
                        fail_start: false,
                    },
                    idx,
                    w,
                    h,
                    fps,
                    PROBE_HARD_TIMEOUT,
                )
            },
        );
        assert_eq!(healthy.status, CheckStatus::Pass);
        assert!(healthy.summary.contains("640x480"));
        assert!(healthy.summary.contains("FPS"));

        let failed_open = check_camera_fps(
            &cfg,
            || {
                vec![CameraDeviceInfo {
                    index: 0,
                    name: "Busy Cam".to_string(),
                    description: String::new(),
                }]
            },
            |idx, w, h, fps| {
                probe_camera_inline(
                    &MockDoctorCamFactory {
                        frame_delay: Duration::from_millis(5),
                        fail_first_frames: 0,
                        fail_start: true,
                    },
                    idx,
                    w,
                    h,
                    fps,
                    PROBE_HARD_TIMEOUT,
                )
            },
        );
        assert_eq!(failed_open.status, CheckStatus::Fail);
        assert!(failed_open.summary.contains("device busy"));
    }

    #[test]
    fn doctor_watchdog_probe_recovers_on_timeout_cleanly() {
        let res = probe_camera_with_watchdog(
            || {
                Box::new(MockDoctorCamFactory {
                    frame_delay: Duration::from_millis(4),
                    fail_first_frames: 0,
                    fail_start: false,
                })
            },
            0,
            640,
            480,
            60,
            Duration::from_secs(2),
        )
        .expect("watchdog probe succeeds");
        assert!(res.measured_fps >= 20.0);
        assert_eq!((res.width, res.height), (640, 480));
    }

    #[test]
    fn doctor_missing_models_without_embed_reports_fail_with_download_hint() {
        let temp_dir = std::env::temp_dir().join(format!(
            "airbornesis_doctor_models_missing_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("mkdir");
        let checks = check_vision_and_providers(&temp_dir, &AppConfig::default());
        let _ = std::fs::remove_dir_all(&temp_dir);

        if cfg!(feature = "embed-models") {
            assert_eq!(checks[0].status, CheckStatus::Pass);
        } else {
            assert_eq!(checks[0].status, CheckStatus::Fail);
            assert!(
                checks[0]
                    .details
                    .iter()
                    .any(|d| d.contains("download_models"))
            );
        }
    }

    #[test]
    fn doctor_missing_hand_net_model_reports_fail_with_fallback_hint() {
        let temp_dir = std::env::temp_dir().join(format!(
            "airbornesis_doctor_handnet_missing_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("mkdir");
        let mut cfg = AppConfig::default();
        cfg.compute.landmark_backend = LandmarkBackend::HandNet;
        let checks = check_vision_and_providers(&temp_dir, &cfg);
        let _ = std::fs::remove_dir_all(&temp_dir);

        if cfg!(feature = "embed-models") && cfg!(feature = "embed-handnet") {
            assert_eq!(checks[0].status, CheckStatus::Pass);
        } else {
            assert_eq!(checks[0].status, CheckStatus::Fail);
            assert!(checks[0].summary.contains("HandNet"));
        }
    }
}

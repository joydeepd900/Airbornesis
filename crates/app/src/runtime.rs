use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use airbornesis_core::{
    ActionEvent, ActionLogEntry, AppConfig, CameraDescriptor, ControlCommand, CorePipeline,
    GestureState, LatencySample, PersonalClickProfile, PreviewFrame, RuntimeBridge, RuntimeStatus,
    TelemetrySnapshot, TouchpadSwipeSyncStatus, UinputStatus,
};
use airbornesis_platform::{
    CameraFactory, CameraSource, GlobalHotkeyGuard, InputInjector, LatestFrameMailbox,
    NokhwaCameraFactory, PlatformError, UinputHealth, check_uinput_health, create_input_injector,
    dispatch_actions_with_workspace_shortcut, enumerate_cameras, read_touchpad_swipe_setting,
};
use airbornesis_vision::{
    VisionEnvironment, VisionError, VisionOutput, VisionPipeline, available_providers,
};

const MAX_LATENCY_HISTORY: usize = 60;
const MAX_ACTION_LOG: usize = 8;
const PREVIEW_INTERVAL: Duration = Duration::from_millis(33);
const TOUCHPAD_SYNC_POLL_INTERVAL: Duration = Duration::from_secs(2);

type SharedInjector = Mutex<Box<dyn InputInjector>>;
type VisionLoadFn =
    dyn Fn(&AppConfig) -> Result<Box<dyn FrameVisionProcessor>, VisionError> + Send + Sync;

static PANIC_INJECTORS: OnceLock<Mutex<Vec<Weak<SharedInjector>>>> = OnceLock::new();
static PANIC_HOOK_ONCE: Once = Once::new();

pub trait FrameVisionProcessor: Send {
    fn process_rgb24(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        config: &AppConfig,
    ) -> Result<VisionOutput, VisionError>;

    fn reload_compute(&mut self, config: &AppConfig) -> Result<(), VisionError>;
    fn reset_tracking(&mut self);
    fn active_provider_name(&self) -> &str;
}

pub struct OnnxVisionProcessor {
    models_dir: PathBuf,
    inner: VisionPipeline,
}

impl OnnxVisionProcessor {
    pub fn load_from_dir_with_env(
        env: &VisionEnvironment,
        models_dir: &std::path::Path,
        config: &AppConfig,
    ) -> Result<Self, VisionError> {
        Ok(Self {
            models_dir: models_dir.to_path_buf(),
            inner: VisionPipeline::load_from_dir_with_env(env, models_dir, config)?,
        })
    }
}

impl FrameVisionProcessor for OnnxVisionProcessor {
    fn process_rgb24(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        config: &AppConfig,
    ) -> Result<VisionOutput, VisionError> {
        self.inner.process_rgb24(rgb, width, height, config)
    }

    fn reload_compute(&mut self, config: &AppConfig) -> Result<(), VisionError> {
        self.inner.reload_from_dir(&self.models_dir, config)
    }

    fn reset_tracking(&mut self) {
        self.inner.reset_tracking();
    }

    fn active_provider_name(&self) -> &str {
        self.inner.active_provider_name()
    }
}

pub type VisionLoader = Box<VisionLoadFn>;
pub type InjectorFactory =
    Box<dyn Fn() -> Result<Box<dyn InputInjector>, PlatformError> + Send + Sync>;
pub type TouchpadSyncReader = Box<dyn Fn() -> TouchpadSwipeSyncStatus + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraRetryPolicy {
    pub retry_delays: Vec<Duration>,
    pub max_consecutive_frame_errors: u32,
}

impl Default for CameraRetryPolicy {
    fn default() -> Self {
        Self {
            retry_delays: vec![
                Duration::from_millis(500),
                Duration::from_secs(1),
                Duration::from_secs(2),
                Duration::from_secs(4),
                Duration::from_secs(8),
            ],
            max_consecutive_frame_errors: 3,
        }
    }
}

pub struct RuntimeDeps {
    pub camera_factory: Box<dyn CameraFactory>,
    pub vision_loader: VisionLoader,
    pub injector_factory: InjectorFactory,
    pub touchpad_sync_reader: TouchpadSyncReader,
    pub skip_camera_enumeration: bool,
    pub enable_global_hotkey: bool,
    pub camera_retry: CameraRetryPolicy,
}

impl RuntimeDeps {
    #[must_use]
    pub fn production(models_dir: PathBuf) -> Self {
        let env_slot: Mutex<Option<VisionEnvironment>> = Mutex::new(None);
        Self {
            camera_factory: Box::new(NokhwaCameraFactory),
            vision_loader: Box::new(move |cfg| {
                VisionPipeline::validate_dir_models_exist(&models_dir, cfg)?;
                let env = {
                    let mut guard = env_slot.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(existing) = guard.as_ref() {
                        existing.clone()
                    } else {
                        let created = VisionEnvironment::init()?;
                        *guard = Some(created.clone());
                        created
                    }
                };
                let proc = OnnxVisionProcessor::load_from_dir_with_env(&env, &models_dir, cfg)?;
                Ok(Box::new(proc))
            }),
            injector_factory: Box::new(create_input_injector),
            touchpad_sync_reader: Box::new(read_touchpad_swipe_setting),
            skip_camera_enumeration: false,
            enable_global_hotkey: true,
            camera_retry: CameraRetryPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CameraParams {
    device_index: u32,
    width: u32,
    height: u32,
    fps: u32,
}

impl CameraParams {
    fn from_config(cfg: &AppConfig) -> Self {
        Self {
            device_index: cfg.camera.device_index,
            width: cfg.camera.preferred_width,
            height: cfg.camera.preferred_height,
            fps: cfg.camera.preferred_fps,
        }
    }
}

pub struct ControllerRuntime {
    bridge: RuntimeBridge,
    stop_flag: Arc<AtomicBool>,
    pause_wake: Arc<(Mutex<()>, Condvar)>,
    mailbox: Arc<LatestFrameMailbox>,
    injector: Arc<Mutex<Box<dyn InputInjector>>>,
    hotkey_guard: Option<GlobalHotkeyGuard>,
    cam_thread: Option<JoinHandle<()>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl ControllerRuntime {
    pub fn start(
        config_path: PathBuf,
        initial_config: AppConfig,
        deps: RuntimeDeps,
    ) -> Result<Self, PlatformError> {
        let initial_config = initial_config.validated();
        let injector = Arc::new(Mutex::new((deps.injector_factory)()?));
        register_panic_release_hook(&injector);

        let cameras = if deps.skip_camera_enumeration {
            Vec::new()
        } else {
            collect_cameras()
        };

        let uinput_status = map_uinput_status(check_uinput_health());
        let profile_path = AppConfig::personal_click_profile_path(&config_path);
        let initial_personal_profile = match PersonalClickProfile::load_optional(&profile_path) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("Warning: failed to load personal click profile ({err}); ignoring.");
                None
            }
        };
        let profile_matches_backend = initial_personal_profile
            .as_ref()
            .is_some_and(|p| p.model_backend == initial_config.compute.landmark_backend);
        let initial_profile_accuracy = if profile_matches_backend {
            initial_personal_profile.as_ref().map(|p| p.train_accuracy)
        } else {
            None
        };
        let initial_touchpad_sync = (deps.touchpad_sync_reader)();
        let initial_telemetry = TelemetrySnapshot {
            status: if initial_config.general.start_paused {
                RuntimeStatus::Paused
            } else {
                RuntimeStatus::Starting
            },
            status_detail: "Initializing vision pipeline...".to_string(),
            tracking_mode_label: "Searching".to_string(),
            gesture_state: GestureState::NoHand,
            active_provider: "CPU".to_string(),
            available_providers: available_providers(),
            cameras,
            uinput_status,
            touchpad_sync: initial_touchpad_sync.clone(),
            paused: initial_config.general.start_paused,
            personal_click_calibrated: profile_matches_backend,
            personal_click_accuracy: initial_profile_accuracy,
            ..TelemetrySnapshot::default()
        };

        let (bridge, cmd_rx) = RuntimeBridge::new(initial_telemetry);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let pause_flag = Arc::new(AtomicBool::new(initial_config.general.start_paused));
        let vision_blocked = Arc::new(AtomicBool::new(false));
        let cam_reset_pending = Arc::new(AtomicBool::new(false));
        let pause_wake = Arc::new((Mutex::new(()), Condvar::new()));
        let mailbox = Arc::new(LatestFrameMailbox::new());
        let cam_params = Arc::new(Mutex::new(CameraParams::from_config(&initial_config)));
        let cam_generation = Arc::new(AtomicU64::new(0));

        let hotkey_guard = if deps.enable_global_hotkey {
            let hk_bridge = bridge.clone();
            Some(GlobalHotkeyGuard::start(
                &initial_config.general.toggle_hotkey,
                move || {
                    hk_bridge.send(ControlCommand::TogglePaused);
                },
            ))
        } else {
            None
        };

        let cam_thread = {
            let camera_factory = deps.camera_factory;
            let retry_policy = deps.camera_retry;
            let skip_enum = deps.skip_camera_enumeration;
            let bridge = bridge.clone();
            let stop_flag = Arc::clone(&stop_flag);
            let pause_flag = Arc::clone(&pause_flag);
            let vision_blocked = Arc::clone(&vision_blocked);
            let cam_reset_pending = Arc::clone(&cam_reset_pending);
            let pause_wake = Arc::clone(&pause_wake);
            let mailbox = Arc::clone(&mailbox);
            let cam_params = Arc::clone(&cam_params);
            let cam_generation = Arc::clone(&cam_generation);
            let cam_injector = Arc::clone(&injector);

            std::thread::Builder::new()
                .name("airbornesis-camera".to_string())
                .spawn(move || {
                    run_camera_loop(CameraArgs {
                        camera_factory,
                        retry_policy,
                        skip_camera_enumeration: skip_enum,
                        bridge,
                        stop_flag,
                        pause_flag,
                        vision_blocked,
                        cam_reset_pending,
                        pause_wake,
                        mailbox,
                        injector: cam_injector,
                        cam_params,
                        cam_generation,
                    });
                })
                .map_err(|err| PlatformError::CameraOpen(err.to_string()))?
        };

        let worker_thread = {
            let vision_loader = deps.vision_loader;
            let touchpad_sync_reader = deps.touchpad_sync_reader;
            let skip_enum = deps.skip_camera_enumeration;
            let bridge = bridge.clone();
            let stop_flag = Arc::clone(&stop_flag);
            let pause_flag = Arc::clone(&pause_flag);
            let vision_blocked = Arc::clone(&vision_blocked);
            let cam_reset_pending = Arc::clone(&cam_reset_pending);
            let pause_wake = Arc::clone(&pause_wake);
            let mailbox = Arc::clone(&mailbox);
            let injector = Arc::clone(&injector);

            std::thread::Builder::new()
                .name("airbornesis-worker".to_string())
                .spawn(move || {
                    run_worker_loop(WorkerArgs {
                        initial_config,
                        initial_touchpad_sync,
                        initial_personal_profile,
                        vision_loader,
                        touchpad_sync_reader,
                        skip_camera_enumeration: skip_enum,
                        bridge,
                        cmd_rx,
                        stop_flag,
                        pause_flag,
                        vision_blocked,
                        cam_reset_pending,
                        pause_wake,
                        mailbox,
                        injector,
                        cam_params,
                        cam_generation,
                    });
                })
                .map_err(|err| PlatformError::InputInit(err.to_string()))?
        };

        Ok(Self {
            bridge,
            stop_flag,
            pause_wake,
            mailbox,
            injector,
            hotkey_guard,
            cam_thread: Some(cam_thread),
            worker_thread: Some(worker_thread),
        })
    }

    #[must_use]
    pub fn bridge(&self) -> &RuntimeBridge {
        &self.bridge
    }

    pub fn shutdown(&mut self) {
        if let Some(mut hk) = self.hotkey_guard.take() {
            hk.stop();
        }
        if self.stop_flag.swap(true, Ordering::AcqRel) {
            if let Some(h) = self.cam_thread.take() {
                let _ = h.join();
            }
            if let Some(h) = self.worker_thread.take() {
                let _ = h.join();
            }
            return;
        }

        let _ = self.bridge.send(ControlCommand::Shutdown);
        self.mailbox.close();
        {
            let (lock, cv) = &*self.pause_wake;
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            cv.notify_all();
        }

        if let Some(h) = self.cam_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }

        let mut inj = self.injector.lock().unwrap_or_else(|e| e.into_inner());
        inj.release_all();
        self.bridge.update_telemetry(|t| {
            t.status = RuntimeStatus::Stopped;
            t.status_detail = "Stopped cleanly".to_string();
            clear_active_pose(t);
        });
    }
}

impl Drop for ControllerRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct WorkerArgs {
    initial_config: AppConfig,
    initial_touchpad_sync: TouchpadSwipeSyncStatus,
    initial_personal_profile: Option<PersonalClickProfile>,
    vision_loader: VisionLoader,
    touchpad_sync_reader: TouchpadSyncReader,
    skip_camera_enumeration: bool,
    bridge: RuntimeBridge,
    cmd_rx: std::sync::mpsc::Receiver<ControlCommand>,
    stop_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    vision_blocked: Arc<AtomicBool>,
    cam_reset_pending: Arc<AtomicBool>,
    pause_wake: Arc<(Mutex<()>, Condvar)>,
    mailbox: Arc<LatestFrameMailbox>,
    injector: Arc<Mutex<Box<dyn InputInjector>>>,
    cam_params: Arc<Mutex<CameraParams>>,
    cam_generation: Arc<AtomicU64>,
}

struct CameraArgs {
    camera_factory: Box<dyn CameraFactory>,
    retry_policy: CameraRetryPolicy,
    skip_camera_enumeration: bool,
    bridge: RuntimeBridge,
    stop_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    vision_blocked: Arc<AtomicBool>,
    cam_reset_pending: Arc<AtomicBool>,
    pause_wake: Arc<(Mutex<()>, Condvar)>,
    mailbox: Arc<LatestFrameMailbox>,
    injector: Arc<SharedInjector>,
    cam_params: Arc<Mutex<CameraParams>>,
    cam_generation: Arc<AtomicU64>,
}

fn run_camera_loop(args: CameraArgs) {
    let CameraArgs {
        camera_factory,
        retry_policy,
        skip_camera_enumeration,
        bridge,
        stop_flag,
        pause_flag,
        vision_blocked,
        cam_reset_pending,
        pause_wake,
        mailbox,
        injector,
        cam_params,
        cam_generation,
    } = args;
    let mut source: Box<dyn CameraSource> = camera_factory.create();
    let mut active_gen = cam_generation.load(Ordering::Acquire);
    let mut retry_attempt: usize = 0;
    let mut consecutive_frame_errors: u32 = 0;
    let mut in_recovery = false;
    let max_frame_errors = retry_policy.max_consecutive_frame_errors.max(1);

    while !stop_flag.load(Ordering::Acquire) {
        if pause_flag.load(Ordering::Acquire) || vision_blocked.load(Ordering::Acquire) {
            if source.is_running() {
                source.stop();
            }
            retry_attempt = 0;
            consecutive_frame_errors = 0;
            in_recovery = false;
            let (lock, cv) = &*pause_wake;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if !stop_flag.load(Ordering::Acquire)
                && (pause_flag.load(Ordering::Acquire) || vision_blocked.load(Ordering::Acquire))
            {
                let _ = cv.wait_timeout(guard, Duration::from_millis(100));
            }
            continue;
        }

        let current_gen = cam_generation.load(Ordering::Acquire);
        if current_gen != active_gen {
            if source.is_running() {
                source.stop();
            }
            active_gen = current_gen;
            retry_attempt = 0;
            consecutive_frame_errors = 0;
        }

        if !source.is_running() {
            let params = *cam_params.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(err) =
                source.start(params.device_index, params.width, params.height, params.fps)
            {
                in_recovery = true;
                handle_camera_retry_or_exhaust(
                    CameraRetryContext {
                        policy: &retry_policy,
                        skip_camera_enumeration,
                        pause_flag: &pause_flag,
                        vision_blocked: &vision_blocked,
                        stop_flag: &stop_flag,
                        pause_wake: &pause_wake,
                        mailbox: &mailbox,
                        injector: &injector,
                        bridge: &bridge,
                        cam_generation: &cam_generation,
                        cam_reset_pending: &cam_reset_pending,
                    },
                    &mut active_gen,
                    &mut retry_attempt,
                    &err.to_string(),
                );
                continue;
            }
            consecutive_frame_errors = 0;
        }

        match source.next_frame() {
            Ok(frame) => {
                consecutive_frame_errors = 0;
                retry_attempt = 0;
                if in_recovery {
                    in_recovery = false;
                    cam_reset_pending.store(true, Ordering::Release);
                    if !vision_blocked.load(Ordering::Acquire)
                        && !pause_flag.load(Ordering::Acquire)
                    {
                        let refreshed = if skip_camera_enumeration {
                            None
                        } else {
                            Some(collect_cameras())
                        };
                        bridge.update_telemetry(|t| {
                            if let Some(cams) = refreshed {
                                t.cameras = cams;
                            }
                            t.status = RuntimeStatus::Standby;
                            t.status_detail = "Camera reconnected; waiting for hand".to_string();
                            t.tracking_mode_label = "Searching".to_string();
                            t.paused = false;
                        });
                    }
                }
                if !pause_flag.load(Ordering::Acquire)
                    && !vision_blocked.load(Ordering::Acquire)
                    && !stop_flag.load(Ordering::Acquire)
                {
                    mailbox.publish(frame);
                }
            }
            Err(err) => {
                consecutive_frame_errors = consecutive_frame_errors.saturating_add(1);
                if consecutive_frame_errors < max_frame_errors {
                    if consecutive_frame_errors >= 2 {
                        injector
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .release_all();
                        cam_reset_pending.store(true, Ordering::Release);
                    }
                    continue;
                }
                source.stop();
                consecutive_frame_errors = 0;
                in_recovery = true;
                handle_camera_retry_or_exhaust(
                    CameraRetryContext {
                        policy: &retry_policy,
                        skip_camera_enumeration,
                        pause_flag: &pause_flag,
                        vision_blocked: &vision_blocked,
                        stop_flag: &stop_flag,
                        pause_wake: &pause_wake,
                        mailbox: &mailbox,
                        injector: &injector,
                        bridge: &bridge,
                        cam_generation: &cam_generation,
                        cam_reset_pending: &cam_reset_pending,
                    },
                    &mut active_gen,
                    &mut retry_attempt,
                    &err.to_string(),
                );
            }
        }
    }

    source.stop();
}

struct CameraRetryContext<'a> {
    policy: &'a CameraRetryPolicy,
    skip_camera_enumeration: bool,
    pause_flag: &'a AtomicBool,
    vision_blocked: &'a AtomicBool,
    stop_flag: &'a AtomicBool,
    pause_wake: &'a (Mutex<()>, Condvar),
    mailbox: &'a LatestFrameMailbox,
    injector: &'a SharedInjector,
    bridge: &'a RuntimeBridge,
    cam_generation: &'a AtomicU64,
    cam_reset_pending: &'a AtomicBool,
}

fn handle_camera_retry_or_exhaust(
    ctx: CameraRetryContext<'_>,
    active_gen: &mut u64,
    retry_attempt: &mut usize,
    err_detail: &str,
) {
    ctx.injector
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release_all();
    ctx.cam_reset_pending.store(true, Ordering::Release);

    if ctx.stop_flag.load(Ordering::Acquire)
        || ctx.pause_flag.load(Ordering::Acquire)
        || ctx.vision_blocked.load(Ordering::Acquire)
    {
        return;
    }

    let refreshed_cameras = if *retry_attempt == 0 && !ctx.skip_camera_enumeration {
        Some(collect_cameras())
    } else {
        None
    };

    let total_retries = ctx.policy.retry_delays.len();
    if *retry_attempt < total_retries {
        let delay = ctx.policy.retry_delays[*retry_attempt];
        *retry_attempt += 1;
        let attempt_num = *retry_attempt;
        ctx.mailbox.clear();
        ctx.bridge.update_telemetry(|t| {
            if let Some(cams) = refreshed_cameras {
                t.cameras = cams;
            }
            t.status = RuntimeStatus::CameraError;
            t.paused = false;
            t.tracking_mode_label = "Reconnecting".to_string();
            t.status_detail = format!(
                "Camera disconnected/unavailable: {err_detail}. Retrying ({attempt_num}/{total_retries} in {:.1}s)...",
                delay.as_secs_f32()
            );
            clear_active_pose(t);
        });

        let wait_start = Instant::now();
        let (lock, cv) = ctx.pause_wake;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while wait_start.elapsed() < delay {
            if ctx.stop_flag.load(Ordering::Acquire)
                || ctx.pause_flag.load(Ordering::Acquire)
                || ctx.vision_blocked.load(Ordering::Acquire)
            {
                return;
            }
            let current_gen = ctx.cam_generation.load(Ordering::Acquire);
            if current_gen != *active_gen {
                *active_gen = current_gen;
                *retry_attempt = 0;
                return;
            }
            let remaining = delay.saturating_sub(wait_start.elapsed());
            if remaining.is_zero() {
                break;
            }
            let (next_guard, wait_res) = cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }
        return;
    }

    let exhausted_msg = if total_retries == 0 {
        format!("Camera disconnected/error (paused): {err_detail}")
    } else {
        format!(
            "Camera unavailable after {total_retries} retries: {err_detail}. Reconnect camera or select another device in Camera tab, then click Resume."
        )
    };
    handle_camera_failure(
        ctx.pause_flag,
        ctx.mailbox,
        ctx.injector,
        ctx.bridge,
        exhausted_msg,
    );
    if !ctx.skip_camera_enumeration {
        let cams = collect_cameras();
        ctx.bridge.update_telemetry(|t| {
            t.cameras = cams;
        });
    }
    *retry_attempt = 0;
}

fn clear_active_pose(t: &mut TelemetrySnapshot) {
    t.gesture_state = GestureState::NoHand;
    t.swipe_origin = None;
    t.swipe_volume_active = false;
    t.latest_landmarks = None;
}

fn handle_camera_failure(
    pause_flag: &AtomicBool,
    mailbox: &LatestFrameMailbox,
    injector: &SharedInjector,
    bridge: &RuntimeBridge,
    detail: String,
) {
    pause_flag.store(true, Ordering::Release);
    mailbox.close();
    injector
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release_all();
    bridge.update_telemetry(|t| {
        t.status = RuntimeStatus::CameraError;
        t.status_detail = detail;
        t.paused = true;
        t.tracking_mode_label = "Camera Error".to_string();
        clear_active_pose(t);
    });
}

struct WorkerState {
    config: AppConfig,
    touchpad_sync: TouchpadSwipeSyncStatus,
    vision: Option<Box<dyn FrameVisionProcessor>>,
    core: CorePipeline,
    bridge: RuntimeBridge,
    pause_flag: Arc<AtomicBool>,
    vision_blocked: Arc<AtomicBool>,
    cam_reset_pending: Arc<AtomicBool>,
    pause_wake: Arc<(Mutex<()>, Condvar)>,
    mailbox: Arc<LatestFrameMailbox>,
    injector: Arc<Mutex<Box<dyn InputInjector>>>,
    cam_params: Arc<Mutex<CameraParams>>,
    cam_generation: Arc<AtomicU64>,
    prev_frame_at: Option<Instant>,
}

impl WorkerState {
    fn refresh_touchpad_sync(&mut self, reader: &TouchpadSyncReader) {
        let next_sync = reader();
        if next_sync != self.touchpad_sync {
            self.touchpad_sync = next_sync.clone();
            let effective = effective_core_config(&self.config, &self.touchpad_sync);
            self.core.update_config(effective);
            self.bridge.update_telemetry(|t| {
                t.touchpad_sync = next_sync;
            });
        }
    }

    fn apply_pause(&mut self, paused: bool) {
        if !paused && (self.vision.is_none() || self.vision_blocked.load(Ordering::Acquire)) {
            return;
        }
        self.pause_flag.store(paused, Ordering::Release);
        if paused {
            self.mailbox.close();
            let _ = self.core.on_pause();
            self.injector
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release_all();
            self.bridge.update_telemetry(|t| {
                t.paused = true;
                t.status = RuntimeStatus::Paused;
                t.status_detail = "Paused".to_string();
                t.tracking_mode_label = "Paused".to_string();
                clear_active_pose(t);
            });
        } else {
            if let Some(vis) = self.vision.as_deref_mut() {
                vis.reset_tracking();
            }
            self.mailbox.reopen();
            self.bridge.update_telemetry(|t| {
                t.paused = false;
                t.status = RuntimeStatus::Standby;
                t.status_detail = "Resuming camera...".to_string();
                t.tracking_mode_label = "Searching".to_string();
            });
        }
        let (lock, cv) = &*self.pause_wake;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_all();
        self.prev_frame_at = None;
    }

    fn set_sandbox_mode(&mut self, enabled: bool) {
        self.bridge.set_sandbox_flag(enabled);
        let _ = self.core.on_pause();
        if enabled {
            self.injector
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release_all();
        }
        self.bridge.update_telemetry(|t| {
            t.sandbox_mode = enabled;
        });
    }
}

fn run_worker_loop(args: WorkerArgs) {
    let WorkerArgs {
        initial_config,
        initial_touchpad_sync,
        initial_personal_profile,
        vision_loader,
        touchpad_sync_reader,
        skip_camera_enumeration,
        bridge,
        cmd_rx,
        stop_flag,
        pause_flag,
        vision_blocked,
        cam_reset_pending,
        pause_wake,
        mailbox,
        injector,
        cam_params,
        cam_generation,
    } = args;

    let vision = load_vision_safe(
        &*vision_loader,
        &initial_config,
        &bridge,
        &pause_flag,
        &vision_blocked,
        &mailbox,
        &pause_wake,
    );
    let effective_initial = effective_core_config(&initial_config, &initial_touchpad_sync);
    let mut core = CorePipeline::new(effective_initial);
    core.set_personal_profile(initial_personal_profile);
    let mut state = WorkerState {
        config: initial_config,
        touchpad_sync: initial_touchpad_sync,
        vision,
        core,
        bridge,
        pause_flag,
        vision_blocked,
        cam_reset_pending,
        pause_wake,
        mailbox,
        injector,
        cam_params,
        cam_generation,
        prev_frame_at: None,
    };

    let start_instant = Instant::now();
    let mut last_sync_poll = Instant::now();
    let mut last_preview_at = Instant::now()
        .checked_sub(PREVIEW_INTERVAL)
        .unwrap_or_else(Instant::now);
    let mut was_paused = state.pause_flag.load(Ordering::Acquire);
    let mut prev_state = GestureState::NoHand;

    while !stop_flag.load(Ordering::Acquire) {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                ControlCommand::SetPaused(paused) => state.apply_pause(paused),
                ControlCommand::TogglePaused => {
                    let next = !state.pause_flag.load(Ordering::Acquire);
                    state.apply_pause(next);
                }
                ControlCommand::ApplyConfig(new_cfg) => {
                    let next_cfg = new_cfg.validated();
                    let cam_changed = CameraParams::from_config(&next_cfg)
                        != CameraParams::from_config(&state.config);
                    let compute_changed = next_cfg.compute != state.config.compute;
                    state.config = next_cfg.clone();
                    if next_cfg.gestures.sync_touchpad_swipes {
                        state.touchpad_sync = (touchpad_sync_reader)();
                        let sync_snapshot = state.touchpad_sync.clone();
                        state.bridge.update_telemetry(|t| {
                            t.touchpad_sync = sync_snapshot;
                        });
                        last_sync_poll = Instant::now();
                    }
                    let effective = effective_core_config(&next_cfg, &state.touchpad_sync);
                    state.core.update_config(effective);
                    let prof_active = state.core.personal_profile_matches_backend();
                    let prof_acc = if prof_active {
                        state.core.personal_profile().map(|p| p.train_accuracy)
                    } else {
                        None
                    };
                    state.bridge.update_telemetry(|t| {
                        t.personal_click_calibrated = prof_active;
                        t.personal_click_accuracy = prof_acc;
                    });

                    if cam_changed {
                        *state.cam_params.lock().unwrap_or_else(|e| e.into_inner()) =
                            CameraParams::from_config(&next_cfg);
                        state.cam_generation.fetch_add(1, Ordering::AcqRel);
                        let was_cam_error =
                            state.bridge.snapshot().status == RuntimeStatus::CameraError;
                        if was_cam_error && state.vision.is_some() {
                            state.apply_pause(false);
                        } else {
                            let (lock, cv) = &*state.pause_wake;
                            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            cv.notify_all();
                        }
                    }
                    if compute_changed {
                        if let Some(ref mut vis) = state.vision {
                            match vis.reload_compute(&next_cfg) {
                                Ok(()) => {
                                    apply_vision_ready(
                                        &state.bridge,
                                        &state.pause_flag,
                                        &state.vision_blocked,
                                        vis.active_provider_name().to_string(),
                                    );
                                }
                                Err(err) => {
                                    apply_vision_error(
                                        &state.bridge,
                                        &state.pause_flag,
                                        &state.vision_blocked,
                                        &state.mailbox,
                                        &state.pause_wake,
                                        err,
                                    );
                                }
                            }
                        } else {
                            state.vision = load_vision_safe(
                                &*vision_loader,
                                &next_cfg,
                                &state.bridge,
                                &state.pause_flag,
                                &state.vision_blocked,
                                &state.mailbox,
                                &state.pause_wake,
                            );
                        }
                    }
                }
                ControlCommand::ApplyPersonalProfile(next_profile) => {
                    state.core.set_personal_profile(next_profile.map(|p| *p));
                    let calibrated = state.core.personal_profile_matches_backend();
                    let accuracy = if calibrated {
                        state.core.personal_profile().map(|p| p.train_accuracy)
                    } else {
                        None
                    };
                    state.bridge.update_telemetry(|t| {
                        t.personal_click_calibrated = calibrated;
                        t.personal_click_accuracy = accuracy;
                    });
                }
                ControlCommand::SetSandboxMode(enabled) => {
                    state.set_sandbox_mode(enabled);
                }
                ControlCommand::RecalibrateReset => {
                    let _ = state.core.on_pause();
                    state
                        .injector
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .release_all();
                    if let Some(v) = state.vision.as_deref_mut() {
                        v.reset_tracking();
                    }
                    state.bridge.update_telemetry(clear_active_pose);
                    state.prev_frame_at = None;
                }
                ControlCommand::RefreshCameras => {
                    let cams = if skip_camera_enumeration {
                        Vec::new()
                    } else {
                        collect_cameras()
                    };
                    state.bridge.update_telemetry(|t| {
                        t.cameras = cams;
                    });
                }
                ControlCommand::Shutdown => {
                    stop_flag.store(true, Ordering::Release);
                    break;
                }
            }
        }

        if stop_flag.load(Ordering::Acquire) {
            break;
        }

        if state.config.gestures.sync_touchpad_swipes
            && last_sync_poll.elapsed() >= TOUCHPAD_SYNC_POLL_INTERVAL
        {
            last_sync_poll = Instant::now();
            state.refresh_touchpad_sync(&touchpad_sync_reader);
        }

        let is_paused_now = state.pause_flag.load(Ordering::Acquire);
        if is_paused_now {
            if !was_paused {
                let _ = state.core.on_pause();
                state
                    .injector
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .release_all();
                state.prev_frame_at = None;
            }
            was_paused = true;
            std::thread::sleep(Duration::from_millis(30));
            continue;
        }
        was_paused = false;

        let Some(ref mut vis) = state.vision else {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };

        if state.cam_reset_pending.swap(false, Ordering::AcqRel) {
            let _ = state.core.on_pause();
            state
                .injector
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release_all();
            vis.reset_tracking();
            state.prev_frame_at = None;
        }

        let Some(frame) = state.mailbox.take_wait(Duration::from_millis(50)) else {
            continue;
        };

        let now = Instant::now();
        let capture_ms = now
            .saturating_duration_since(frame.captured_at)
            .as_secs_f32()
            * 1000.0;
        let dt = state
            .prev_frame_at
            .map(|p| now.saturating_duration_since(p).as_secs_f32())
            .unwrap_or(1.0 / 60.0)
            .clamp(1e-3, 0.25);
        state.prev_frame_at = Some(now);

        let vis_out =
            match vis.process_rgb24(&frame.rgb24, frame.width, frame.height, state.core.config()) {
                Ok(out) => out,
                Err(err) => {
                    state.bridge.update_telemetry(|t| {
                        t.status_detail = format!("Vision error: {err}");
                    });
                    continue;
                }
            };

        state.core.set_frame_dimensions(frame.width, frame.height);
        let batch =
            state
                .core
                .update_with_action(vis_out.landmarks.as_ref(), vis_out.action_hint, dt);
        let next_state = state.core.state();
        let display_landmarks = if vis_out.landmarks.is_some() {
            state.core.latest_landmarks().copied().or(vis_out.landmarks)
        } else {
            None
        };

        if !state.bridge.is_sandbox_mode() && !batch.is_empty() {
            let mut inj = state.injector.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(err) = dispatch_actions_with_workspace_shortcut(
                &mut **inj,
                &batch,
                state.core.config().gestures.linux_workspace_shortcut,
            ) {
                inj.release_all();
                state.bridge.update_telemetry(|t| {
                    t.status_detail = format!("Input dispatch warning: {err}");
                });
            }
        }

        let elapsed_ms = start_instant.elapsed().as_millis() as u64;
        let total_ms = capture_ms + vis_out.timings.total_ms;
        let fps = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        let status = if vis_out.landmarks.is_some() {
            RuntimeStatus::Active
        } else {
            RuntimeStatus::Standby
        };
        let tracking_label = match vis_out.timings.mode {
            airbornesis_vision::TrackingMode::Searching => {
                if vis_out.timings.throttled_idle {
                    "Idle Search".to_string()
                } else {
                    "Searching".to_string()
                }
            }
            airbornesis_vision::TrackingMode::Tracking => "Tracking".to_string(),
        };

        let should_publish_preview = state.bridge.is_preview_enabled()
            && now.duration_since(last_preview_at) >= PREVIEW_INTERVAL;
        if should_publish_preview {
            last_preview_at = now;
            state.bridge.publish_preview(PreviewFrame {
                width: frame.width,
                height: frame.height,
                rgb24: frame.rgb24,
                landmarks: display_landmarks,
                state: next_state,
                mirror_horizontal: state.core.config().camera.mirror_horizontal,
                sequence: frame.sequence,
            });
        }

        state.bridge.update_telemetry(|t| {
            t.status = status;
            t.status_detail = match status {
                RuntimeStatus::Active => format!("Active ({:.1} ms)", total_ms),
                RuntimeStatus::Standby => "Waiting for hand".to_string(),
                _ => t.status_detail.clone(),
            };
            t.tracking_mode_label = tracking_label;
            t.gesture_state = next_state;
            t.swipe_origin = state.core.swipe_origin();
            t.swipe_volume_active = state.core.is_volume_glide_active();
            t.paused = false;
            t.latest_landmarks = display_landmarks;
            t.latency = LatencySample {
                capture_ms,
                palm_ms: vis_out.timings.palm_ms,
                landmark_ms: vis_out.timings.landmark_ms,
                total_ms,
                fps,
            };
            t.latency_history_ms.push(total_ms);
            if t.latency_history_ms.len() > MAX_LATENCY_HISTORY {
                let drop_count = t.latency_history_ms.len() - MAX_LATENCY_HISTORY;
                t.latency_history_ms.drain(0..drop_count);
            }

            if next_state != prev_state {
                push_log_entry(
                    &mut t.action_log,
                    elapsed_ms,
                    next_state,
                    format!("State -> {next_state:?}"),
                );
            }
            for ev in &batch {
                if let Some(msg) = format_log_action(*ev) {
                    push_log_entry(&mut t.action_log, elapsed_ms, next_state, msg);
                }
            }
        });
        prev_state = next_state;
    }

    let _ = state.core.on_pause();
    state
        .injector
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release_all();
}

fn load_vision_safe(
    loader: &VisionLoadFn,
    config: &AppConfig,
    bridge: &RuntimeBridge,
    pause_flag: &AtomicBool,
    vision_blocked: &AtomicBool,
    mailbox: &LatestFrameMailbox,
    pause_wake: &(Mutex<()>, Condvar),
) -> Option<Box<dyn FrameVisionProcessor>> {
    match loader(config) {
        Ok(proc) => {
            let ep = proc.active_provider_name().to_string();
            apply_vision_ready(bridge, pause_flag, vision_blocked, ep);
            Some(proc)
        }
        Err(err) => {
            apply_vision_error(bridge, pause_flag, vision_blocked, mailbox, pause_wake, err);
            None
        }
    }
}

fn apply_vision_ready(
    bridge: &RuntimeBridge,
    pause_flag: &AtomicBool,
    vision_blocked: &AtomicBool,
    ep: String,
) {
    vision_blocked.store(false, Ordering::Release);
    let paused_now = pause_flag.load(Ordering::Acquire);
    bridge.update_telemetry(|t| {
        t.active_provider = ep;
        if matches!(
            t.status,
            RuntimeStatus::Starting | RuntimeStatus::ModelsMissing | RuntimeStatus::VisionError
        ) {
            t.status = if paused_now {
                RuntimeStatus::Paused
            } else {
                RuntimeStatus::Standby
            };
            t.status_detail = "Ready".to_string();
            t.tracking_mode_label = if paused_now {
                "Paused".to_string()
            } else {
                "Searching".to_string()
            };
        }
    });
}

fn apply_vision_error(
    bridge: &RuntimeBridge,
    pause_flag: &AtomicBool,
    vision_blocked: &AtomicBool,
    mailbox: &LatestFrameMailbox,
    pause_wake: &(Mutex<()>, Condvar),
    err: VisionError,
) {
    let is_missing = matches!(
        err,
        VisionError::ModelsMissing { .. } | VisionError::HandNetModelMissing { .. }
    );
    vision_blocked.store(true, Ordering::Release);
    pause_flag.store(true, Ordering::Release);
    mailbox.close();
    bridge.update_telemetry(|t| {
        t.status = if is_missing {
            RuntimeStatus::ModelsMissing
        } else {
            RuntimeStatus::VisionError
        };
        t.status_detail = err.to_string();
        t.paused = true;
        t.tracking_mode_label = if is_missing {
            "Models Missing".to_string()
        } else {
            "Vision Error".to_string()
        };
        clear_active_pose(t);
    });
    let (lock, cv) = pause_wake;
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    cv.notify_all();
}

fn register_panic_release_hook(injector: &Arc<Mutex<Box<dyn InputInjector>>>) {
    let registry = PANIC_INJECTORS.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut list = registry.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.push(Arc::downgrade(injector));
    }

    PANIC_HOOK_ONCE.call_once(|| {
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Some(reg) = PANIC_INJECTORS.get()
                && let Ok(list) = reg.try_lock()
            {
                for weak in list.iter() {
                    if let Some(arc) = weak.upgrade()
                        && let Ok(mut inj) = arc.try_lock()
                    {
                        inj.release_all();
                    }
                }
            }
            prev_hook(info);
        }));
    });
}

fn effective_core_config(user_cfg: &AppConfig, sync: &TouchpadSwipeSyncStatus) -> AppConfig {
    let mut cfg = user_cfg.clone();
    let (h3, v3) = cfg.gestures.effective_three_finger_actions(sync);
    let (h4, v4) = cfg.gestures.effective_four_finger_actions(sync);
    cfg.gestures.swipe_horizontal_action = h3;
    cfg.gestures.swipe_vertical_action = v3;
    cfg.gestures.four_finger_swipe_horizontal_action = h4;
    cfg.gestures.four_finger_swipe_vertical_action = v4;
    cfg.validated()
}

fn collect_cameras() -> Vec<CameraDescriptor> {
    enumerate_cameras()
        .into_iter()
        .map(|c| CameraDescriptor {
            index: c.index,
            name: c.name,
            description: c.description,
        })
        .collect()
}

fn map_uinput_status(health: UinputHealth) -> UinputStatus {
    match health {
        UinputHealth::Available => UinputStatus::Available,
        UinputHealth::PermissionDenied => UinputStatus::PermissionDenied,
        UinputHealth::MissingDevice => UinputStatus::MissingDevice,
        UinputHealth::NotApplicable => UinputStatus::NotApplicable,
    }
}

fn push_log_entry(
    log: &mut Vec<ActionLogEntry>,
    elapsed_ms: u64,
    state: GestureState,
    summary: String,
) {
    log.push(ActionLogEntry {
        elapsed_ms,
        state,
        summary,
    });
    if log.len() > MAX_ACTION_LOG {
        let drop_n = log.len() - MAX_ACTION_LOG;
        log.drain(0..drop_n);
    }
}

fn format_log_action(event: ActionEvent) -> Option<String> {
    match event {
        ActionEvent::MoveRelative { .. }
        | ActionEvent::MoveAbsolute { .. }
        | ActionEvent::ZoomModifier(_) => None,
        ActionEvent::MouseDown(b) => Some(format!("MouseDown({b:?})")),
        ActionEvent::MouseUp(b) => Some(format!("MouseUp({b:?})")),
        ActionEvent::Scroll {
            dx_hi_res,
            dy_hi_res,
        } => Some(format!("Scroll({dx_hi_res}, {dy_hi_res})")),
        ActionEvent::ZoomWheel { delta_hi_res } => Some(format!("Zoom({delta_hi_res:+})")),
        ActionEvent::KeyCombo { len, .. } => Some(format!("KeyCombo({len} keys)")),
        ActionEvent::Shortcut(s) => Some(format!("Shortcut({s:?})")),
        ActionEvent::ReleaseAll => Some("ReleaseAll".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use airbornesis_core::{HandLandmarks, MouseButton, Vec3, VirtualKey};
    use airbornesis_platform::RawFrame;
    use airbornesis_vision::VisionTimings;
    use std::sync::atomic::AtomicUsize;

    fn make_open_hand(anchor_x: f32) -> HandLandmarks {
        let mut pts = [Vec3::ZERO; 21];
        pts[0] = Vec3::new(anchor_x, 0.70, 0.0);
        pts[5] = Vec3::new(anchor_x - 0.04, 0.50, 0.0);
        pts[9] = Vec3::new(anchor_x, 0.50, 0.0);
        pts[13] = Vec3::new(anchor_x + 0.04, 0.50, 0.0);
        pts[17] = Vec3::new(anchor_x + 0.08, 0.52, 0.0);
        for &(pip, tip, x_off) in &[(6, 8, -0.04), (10, 12, 0.0), (14, 16, 0.04), (18, 20, 0.08)] {
            pts[pip] = Vec3::new(anchor_x + x_off, 0.40, 0.0);
            pts[tip] = Vec3::new(anchor_x + x_off, 0.28, 0.0);
        }
        pts[4] = Vec3::new(anchor_x - 0.14, 0.46, 0.0);
        HandLandmarks {
            points: pts,
            confidence: 0.98,
            is_right_hand: true,
            ..HandLandmarks::default()
        }
    }

    struct FakeCamera {
        running: bool,
        seq: u64,
        fail_start: Arc<AtomicBool>,
        fail_next: Arc<AtomicBool>,
        transient_fails_remaining: Arc<AtomicUsize>,
        start_attempts: Arc<AtomicUsize>,
        stop_count: Arc<AtomicUsize>,
    }

    impl CameraSource for FakeCamera {
        fn start(&mut self, _: u32, _: u32, _: u32, _: u32) -> Result<(), PlatformError> {
            self.start_attempts.fetch_add(1, Ordering::Relaxed);
            if self.fail_start.load(Ordering::Acquire) {
                return Err(PlatformError::CameraOpen("camera busy or unplugged".into()));
            }
            self.running = true;
            Ok(())
        }
        fn next_frame(&mut self) -> Result<RawFrame, PlatformError> {
            let rem = self.transient_fails_remaining.load(Ordering::Acquire);
            if rem > 0
                && self
                    .transient_fails_remaining
                    .compare_exchange(rem, rem - 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return Err(PlatformError::CameraCapture("transient jpeg error".into()));
            }
            if self.fail_next.load(Ordering::Acquire) {
                return Err(PlatformError::CameraCapture("unplugged".into()));
            }
            std::thread::sleep(Duration::from_millis(5));
            self.seq += 1;
            Ok(RawFrame {
                width: 4,
                height: 4,
                rgb24: vec![128; 48],
                captured_at: Instant::now(),
                sequence: self.seq,
            })
        }
        fn stop(&mut self) {
            if self.running {
                self.running = false;
                self.stop_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        fn is_running(&self) -> bool {
            self.running
        }
    }

    struct FakeCameraFactory {
        fail_start: Arc<AtomicBool>,
        fail_next: Arc<AtomicBool>,
        transient_fails_remaining: Arc<AtomicUsize>,
        start_attempts: Arc<AtomicUsize>,
        stop_count: Arc<AtomicUsize>,
    }

    impl CameraFactory for FakeCameraFactory {
        fn create(&self) -> Box<dyn CameraSource> {
            Box::new(FakeCamera {
                running: false,
                seq: 0,
                fail_start: Arc::clone(&self.fail_start),
                fail_next: Arc::clone(&self.fail_next),
                transient_fails_remaining: Arc::clone(&self.transient_fails_remaining),
                start_attempts: Arc::clone(&self.start_attempts),
                stop_count: Arc::clone(&self.stop_count),
            })
        }
    }

    struct FakeVision {
        step: usize,
        reloaded: bool,
    }

    impl FrameVisionProcessor for FakeVision {
        fn process_rgb24(
            &mut self,
            _: &[u8],
            _: u32,
            _: u32,
            _: &AppConfig,
        ) -> Result<VisionOutput, VisionError> {
            self.step += 1;
            let x = 0.35 + (self.step as f32 * 0.005).min(0.30);
            Ok(VisionOutput {
                landmarks: Some(make_open_hand(x)),
                action_hint: None,
                roi: None,
                timings: VisionTimings::default(),
            })
        }
        fn reload_compute(&mut self, _: &AppConfig) -> Result<(), VisionError> {
            self.reloaded = true;
            Ok(())
        }
        fn reset_tracking(&mut self) {}
        fn active_provider_name(&self) -> &str {
            if self.reloaded {
                "FakeReloaded"
            } else {
                "FakeCPU"
            }
        }
    }

    #[derive(Default)]
    struct InjectorStats {
        moves: AtomicUsize,
        releases: AtomicUsize,
    }

    struct SpyInjector {
        stats: Arc<InjectorStats>,
    }

    impl InputInjector for SpyInjector {
        fn move_relative(&mut self, _: i32, _: i32) -> Result<(), PlatformError> {
            self.stats.moves.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn move_absolute(&mut self, _: f32, _: f32) -> Result<(), PlatformError> {
            self.stats.moves.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn mouse_button(&mut self, _: MouseButton, _: bool) -> Result<(), PlatformError> {
            Ok(())
        }
        fn scroll(&mut self, _: i32, _: i32) -> Result<(), PlatformError> {
            Ok(())
        }
        fn key_combo(&mut self, _: &[VirtualKey]) -> Result<(), PlatformError> {
            Ok(())
        }
        fn zoom_wheel(&mut self, _: i32) -> Result<(), PlatformError> {
            Ok(())
        }
        fn set_zoom_modifier(&mut self, _: bool) -> Result<(), PlatformError> {
            Ok(())
        }
        fn release_all(&mut self) {
            self.stats.releases.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn fake_deps_with_retry(
        fail_start: Arc<AtomicBool>,
        fail_cam: Arc<AtomicBool>,
        transient_fails: Arc<AtomicUsize>,
        start_attempts: Arc<AtomicUsize>,
        stop_count: Arc<AtomicUsize>,
        inj_stats: Arc<InjectorStats>,
        camera_retry: CameraRetryPolicy,
    ) -> RuntimeDeps {
        RuntimeDeps {
            camera_factory: Box::new(FakeCameraFactory {
                fail_start,
                fail_next: fail_cam,
                transient_fails_remaining: transient_fails,
                start_attempts,
                stop_count,
            }),
            vision_loader: Box::new(|_| {
                Ok(Box::new(FakeVision {
                    step: 0,
                    reloaded: false,
                }))
            }),
            injector_factory: Box::new(move || {
                Ok(Box::new(SpyInjector {
                    stats: Arc::clone(&inj_stats),
                }))
            }),
            touchpad_sync_reader: Box::new(TouchpadSwipeSyncStatus::default),
            skip_camera_enumeration: true,
            enable_global_hotkey: false,
            camera_retry,
        }
    }

    fn fake_deps(
        fail_cam: Arc<AtomicBool>,
        stop_count: Arc<AtomicUsize>,
        inj_stats: Arc<InjectorStats>,
    ) -> RuntimeDeps {
        fake_deps_with_retry(
            Arc::new(AtomicBool::new(false)),
            fail_cam,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            stop_count,
            inj_stats,
            CameraRetryPolicy {
                retry_delays: vec![Duration::from_millis(15), Duration::from_millis(25)],
                max_consecutive_frame_errors: 3,
            },
        )
    }

    fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < timeout {
            if cond() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        cond()
    }

    #[test]
    fn runtime_processes_frames_and_releases_all_on_pause_and_shutdown() {
        let fail_cam = Arc::new(AtomicBool::new(false));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps(
            Arc::clone(&fail_cam),
            Arc::clone(&stop_count),
            Arc::clone(&inj_stats),
        );

        let cfg = AppConfig::default();
        let mut rt = ControllerRuntime::start(PathBuf::from("unused.toml"), cfg, deps)
            .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            inj_stats.moves.load(Ordering::Relaxed) > 0
                && rt.bridge().snapshot().status == RuntimeStatus::Active
        }));

        let releases_before_pause = inj_stats.releases.load(Ordering::Relaxed);
        rt.bridge().send(ControlCommand::SetPaused(true));
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Paused
                && stop_count.load(Ordering::Relaxed) >= 1
                && inj_stats.releases.load(Ordering::Relaxed) > releases_before_pause
        }));

        let releases_before_shutdown = inj_stats.releases.load(Ordering::Relaxed);
        rt.shutdown();
        assert!(inj_stats.releases.load(Ordering::Relaxed) > releases_before_shutdown);
    }

    #[test]
    fn runtime_sandbox_mode_suppresses_os_input_injection() {
        let fail_cam = Arc::new(AtomicBool::new(false));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps(fail_cam, stop_count, Arc::clone(&inj_stats));

        let mut cfg = AppConfig::default();
        cfg.general.start_paused = false;
        let mut rt = ControllerRuntime::start(PathBuf::from("unused.toml"), cfg, deps)
            .expect("start runtime");

        rt.bridge().send(ControlCommand::SetSandboxMode(true));
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().sandbox_mode
        }));

        let moves_after_sandbox = inj_stats.moves.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(inj_stats.moves.load(Ordering::Relaxed), moves_after_sandbox);
        assert!(rt.bridge().snapshot().latest_landmarks.is_some());

        rt.shutdown();
    }

    #[test]
    fn runtime_missing_models_reports_status_without_panicking() {
        let deps = RuntimeDeps {
            camera_factory: Box::new(FakeCameraFactory {
                fail_start: Arc::new(AtomicBool::new(false)),
                fail_next: Arc::new(AtomicBool::new(false)),
                transient_fails_remaining: Arc::new(AtomicUsize::new(0)),
                start_attempts: Arc::new(AtomicUsize::new(0)),
                stop_count: Arc::new(AtomicUsize::new(0)),
            }),
            vision_loader: Box::new(|_| {
                Err(VisionError::ModelsMissing {
                    palm_path: PathBuf::from("a.onnx"),
                    handpose_path: PathBuf::from("b.onnx"),
                })
            }),
            injector_factory: Box::new(|| {
                Ok(Box::new(SpyInjector {
                    stats: Arc::new(InjectorStats::default()),
                }))
            }),
            touchpad_sync_reader: Box::new(TouchpadSwipeSyncStatus::default),
            skip_camera_enumeration: true,
            enable_global_hotkey: false,
            camera_retry: CameraRetryPolicy::default(),
        };

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::ModelsMissing
        }));
        assert!(
            rt.bridge()
                .snapshot()
                .status_detail
                .contains("download_models")
        );

        // Unpausing while models are missing must remain blocked in ModelsMissing.
        rt.bridge().send(ControlCommand::SetPaused(false));
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(rt.bridge().snapshot().status, RuntimeStatus::ModelsMissing);
        assert!(rt.bridge().snapshot().paused);

        rt.shutdown();
    }

    #[test]
    fn runtime_camera_error_auto_pauses_and_releases_all() {
        let fail_cam = Arc::new(AtomicBool::new(true));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps(
            Arc::clone(&fail_cam),
            Arc::clone(&stop_count),
            Arc::clone(&inj_stats),
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::CameraError
                && rt.bridge().snapshot().paused
        }));
        assert!(inj_stats.releases.load(Ordering::Relaxed) >= 1);
        let err_snap = rt.bridge().snapshot();
        assert_eq!(err_snap.gesture_state, GestureState::NoHand);
        assert_eq!(err_snap.swipe_origin, None);
        assert!(err_snap.latest_landmarks.is_none());

        // Replug & resume recovers cleanly.
        fail_cam.store(false, Ordering::Release);
        rt.bridge().send(ControlCommand::SetPaused(false));
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Active && !rt.bridge().snapshot().paused
        }));
        rt.shutdown();
    }

    #[test]
    fn runtime_failure_clears_stale_swipe_origin_deterministically() {
        let initial = TelemetrySnapshot {
            status: RuntimeStatus::Active,
            gesture_state: GestureState::IndexSwipeArmed,
            swipe_origin: Some(airbornesis_core::Vec2::new(0.42, 0.55)),
            swipe_volume_active: true,
            latest_landmarks: Some(make_open_hand(0.42)),
            ..TelemetrySnapshot::default()
        };
        let (bridge, _rx) = RuntimeBridge::new(initial);
        let pause_flag = AtomicBool::new(false);
        let mailbox = LatestFrameMailbox::new();
        let inj_stats = Arc::new(InjectorStats::default());
        let injector: SharedInjector = Mutex::new(Box::new(SpyInjector {
            stats: Arc::clone(&inj_stats),
        }));

        handle_camera_failure(
            &pause_flag,
            &mailbox,
            &injector,
            &bridge,
            "unplugged".to_string(),
        );
        let snap = bridge.snapshot();
        assert!(pause_flag.load(Ordering::Acquire));
        assert_eq!(snap.status, RuntimeStatus::CameraError);
        assert!(snap.paused);
        assert_eq!(snap.gesture_state, GestureState::NoHand);
        assert_eq!(snap.swipe_origin, None);
        assert!(!snap.swipe_volume_active);
        assert!(snap.latest_landmarks.is_none());
        assert_eq!(inj_stats.releases.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn runtime_live_config_patch_updates_config_and_preview_gate() {
        let fail_cam = Arc::new(AtomicBool::new(false));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps(fail_cam, stop_count, inj_stats);

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        rt.bridge().set_preview_enabled(true);
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().take_preview().is_some()
        }));

        let mut patched = AppConfig::default();
        patched.pointer.sensitivity = 2.0;
        patched.compute.intra_threads = 4;
        assert!(
            rt.bridge()
                .send(ControlCommand::ApplyConfig(Box::new(patched)))
        );
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().active_provider == "FakeReloaded"
        }));
        rt.shutdown();
    }

    #[test]
    fn runtime_touchpad_sync_overrides_swipe_when_enabled_and_preserves_manual_when_toggled_off() {
        use airbornesis_core::{SwipeHorizontalAction, SwipeVerticalAction};
        use airbornesis_platform::map_windows_touchpad_slides;

        let mut user_cfg = AppConfig::default();
        user_cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::Disabled;
        user_cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Disabled;
        user_cfg.gestures.four_finger_swipe_horizontal_action = SwipeHorizontalAction::Disabled;
        user_cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::Disabled;
        user_cfg.gestures.sync_touchpad_swipes = true;

        let mixed = map_windows_touchpad_slides(Some(2), Some(3));
        assert!(mixed.unsupported_note.is_none());
        let eff_on = effective_core_config(&user_cfg, &mixed);
        assert_eq!(
            eff_on.gestures.swipe_horizontal_action,
            SwipeHorizontalAction::VirtualDesktop
        );
        assert_eq!(
            eff_on.gestures.swipe_vertical_action,
            SwipeVerticalAction::Overview
        );
        assert_eq!(
            eff_on.gestures.four_finger_swipe_horizontal_action,
            SwipeHorizontalAction::MediaTracks
        );
        assert_eq!(
            eff_on.gestures.four_finger_swipe_vertical_action,
            SwipeVerticalAction::Volume
        );

        user_cfg.gestures.swap_swipe_fingers = true;
        let swapped_eff = effective_core_config(&user_cfg, &mixed);
        assert!(swapped_eff.gestures.swap_swipe_fingers);
        assert_eq!(
            swapped_eff.gestures.effective_index_bank(&mixed),
            (
                true,
                SwipeHorizontalAction::VirtualDesktop,
                SwipeVerticalAction::Overview
            )
        );
        assert_eq!(
            swapped_eff.gestures.effective_pinky_bank(&mixed),
            (
                true,
                SwipeHorizontalAction::MediaTracks,
                SwipeVerticalAction::Volume
            )
        );

        user_cfg.gestures.sync_touchpad_swipes = false;
        let eff_off = effective_core_config(&user_cfg, &mixed);
        assert_eq!(
            eff_off.gestures.swipe_horizontal_action,
            SwipeHorizontalAction::Disabled
        );
        assert_eq!(
            eff_off.gestures.swipe_vertical_action,
            SwipeVerticalAction::Disabled
        );
        assert_eq!(
            eff_off.gestures.four_finger_swipe_horizontal_action,
            SwipeHorizontalAction::Disabled
        );
        assert_eq!(
            eff_off.gestures.four_finger_swipe_vertical_action,
            SwipeVerticalAction::Disabled
        );
    }

    #[test]
    fn runtime_transient_frame_errors_recover_without_stopping_camera() {
        let transient_fails = Arc::new(AtomicUsize::new(2));
        let start_attempts = Arc::new(AtomicUsize::new(0));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps_with_retry(
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&transient_fails),
            Arc::clone(&start_attempts),
            Arc::clone(&stop_count),
            Arc::clone(&inj_stats),
            CameraRetryPolicy {
                retry_delays: vec![Duration::from_millis(20)],
                max_consecutive_frame_errors: 3,
            },
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Active
                && inj_stats.moves.load(Ordering::Relaxed) > 0
        }));
        assert_eq!(transient_fails.load(Ordering::Acquire), 0);
        assert_eq!(start_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(stop_count.load(Ordering::Relaxed), 0);
        rt.shutdown();
    }

    #[test]
    fn runtime_camera_recovers_automatically_during_bounded_retry_backoff() {
        let fail_start = Arc::new(AtomicBool::new(true));
        let fail_next = Arc::new(AtomicBool::new(false));
        let start_attempts = Arc::new(AtomicUsize::new(0));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps_with_retry(
            Arc::clone(&fail_start),
            Arc::clone(&fail_next),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&start_attempts),
            Arc::clone(&stop_count),
            Arc::clone(&inj_stats),
            CameraRetryPolicy {
                retry_delays: vec![
                    Duration::from_millis(40),
                    Duration::from_millis(80),
                    Duration::from_millis(120),
                ],
                max_consecutive_frame_errors: 3,
            },
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            let snap = rt.bridge().snapshot();
            snap.status == RuntimeStatus::CameraError
                && !snap.paused
                && snap.tracking_mode_label == "Reconnecting"
                && start_attempts.load(Ordering::Relaxed) >= 1
        }));

        // Simulate camera becoming available mid-backoff without manual Resume.
        fail_start.store(false, Ordering::Release);
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Active && !rt.bridge().snapshot().paused
        }));

        // Now simulate a mid-stream disconnect and automatic recovery.
        fail_next.store(true, Ordering::Release);
        assert!(wait_until(Duration::from_secs(2), || {
            let snap = rt.bridge().snapshot();
            snap.status == RuntimeStatus::CameraError
                && !snap.paused
                && stop_count.load(Ordering::Relaxed) >= 1
        }));
        fail_next.store(false, Ordering::Release);
        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Active && !rt.bridge().snapshot().paused
        }));

        rt.shutdown();
    }

    #[test]
    fn runtime_switching_camera_recovers_from_paused_camera_error() {
        let fail_start = Arc::new(AtomicBool::new(true));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let inj_stats = Arc::new(InjectorStats::default());
        let deps = fake_deps_with_retry(
            Arc::clone(&fail_start),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            stop_count,
            inj_stats,
            CameraRetryPolicy {
                retry_delays: vec![Duration::from_millis(10)],
                max_consecutive_frame_errors: 2,
            },
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            let snap = rt.bridge().snapshot();
            snap.status == RuntimeStatus::CameraError && snap.paused
        }));

        fail_start.store(false, Ordering::Release);
        let mut next_cfg = AppConfig::default();
        next_cfg.camera.device_index = 1;
        rt.bridge()
            .send(ControlCommand::ApplyConfig(Box::new(next_cfg)));

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::Active && !rt.bridge().snapshot().paused
        }));
        rt.shutdown();
    }

    #[test]
    fn runtime_shutdown_during_camera_retry_backoff_completes_promptly() {
        let fail_start = Arc::new(AtomicBool::new(true));
        let deps = fake_deps_with_retry(
            fail_start,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(InjectorStats::default()),
            CameraRetryPolicy {
                retry_delays: vec![Duration::from_secs(10)],
                max_consecutive_frame_errors: 2,
            },
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().status == RuntimeStatus::CameraError
        }));

        let start = Instant::now();
        rt.shutdown();
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "shutdown must wake retry backoff immediately, took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn runtime_start_ok_but_capture_fail_still_exhausts_bounded_retries() {
        let fail_next = Arc::new(AtomicBool::new(true));
        let start_attempts = Arc::new(AtomicUsize::new(0));
        let deps = fake_deps_with_retry(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&fail_next),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&start_attempts),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(InjectorStats::default()),
            CameraRetryPolicy {
                retry_delays: vec![Duration::from_millis(10), Duration::from_millis(15)],
                max_consecutive_frame_errors: 2,
            },
        );

        let mut rt =
            ControllerRuntime::start(PathBuf::from("unused.toml"), AppConfig::default(), deps)
                .expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            let snap = rt.bridge().snapshot();
            snap.status == RuntimeStatus::CameraError && snap.paused
        }));
        assert_eq!(start_attempts.load(Ordering::Relaxed), 3);
        rt.shutdown();
    }

    #[test]
    fn runtime_applies_and_persists_personal_click_profile() {
        use airbornesis_core::{
            HandLandmarks, PersonalClickProfile, Vec3, fit_personal_click_profile,
            landmarks::{
                INDEX_DIP, INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, PINKY_MCP,
                PINKY_TIP, RING_MCP, RING_TIP, THUMB_IP, THUMB_MCP, THUMB_TIP, WRIST,
            },
        };
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "airbornesis_rt_profile_test_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let cfg_path = dir.join("config.toml");

        let make_pose = |mode: usize, i: usize| -> HandLandmarks {
            let mut pts = [Vec3::ZERO; 21];
            pts[WRIST] = Vec3::new(0.5, 0.7, 0.0);
            pts[MIDDLE_MCP] = Vec3::new(0.5, 0.5, 0.0);
            pts[INDEX_MCP] = Vec3::new(0.45, 0.51, 0.0);
            pts[RING_MCP] = Vec3::new(0.55, 0.52, 0.0);
            pts[PINKY_MCP] = Vec3::new(0.59, 0.54, 0.0);
            pts[THUMB_MCP] = Vec3::new(0.42, 0.60, 0.0);
            pts[THUMB_IP] = Vec3::new(0.40, 0.54, 0.0);
            pts[INDEX_PIP] = Vec3::new(0.45, 0.43, 0.0);
            pts[INDEX_DIP] = Vec3::new(0.45, 0.37, 0.0);
            pts[INDEX_TIP] = Vec3::new(0.45 + i as f32 * 0.0005, 0.32, 0.0);
            pts[MIDDLE_TIP] = Vec3::new(0.50, 0.30, 0.0);
            pts[RING_TIP] = Vec3::new(0.55, 0.33, 0.0);
            pts[PINKY_TIP] = Vec3::new(0.59, 0.38, 0.0);
            pts[THUMB_TIP] = match mode {
                0 => Vec3::new(0.36, 0.33, 0.0),
                1 => Vec3::new(0.43, 0.33, 0.0),
                _ => Vec3::new(0.50, 0.33, 0.0),
            };
            HandLandmarks {
                points: pts,
                world_points: None,
                confidence: 0.98,
                is_right_hand: true,
            }
        };

        let open: Vec<_> = (0..15).map(|i| make_pose(0, i)).collect();
        let left: Vec<_> = (0..15).map(|i| make_pose(1, i)).collect();
        let right: Vec<_> = (0..15).map(|i| make_pose(2, i)).collect();
        let (profile, _) = fit_personal_click_profile(&open, &left, &right).expect("fit profile");
        let prof_path = AppConfig::personal_click_profile_path(&cfg_path);
        profile.save_atomic(&prof_path).expect("save profile");
        assert!(PersonalClickProfile::load_optional(&prof_path).is_ok());

        let deps = fake_deps(
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(InjectorStats::default()),
        );
        let mut rt =
            ControllerRuntime::start(cfg_path, AppConfig::default(), deps).expect("start runtime");

        assert!(wait_until(Duration::from_secs(2), || {
            rt.bridge().snapshot().personal_click_calibrated
        }));
        rt.bridge().send(ControlCommand::ApplyPersonalProfile(None));
        assert!(wait_until(Duration::from_secs(2), || {
            !rt.bridge().snapshot().personal_click_calibrated
        }));

        rt.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_log_action_ignores_zoom_modifier() {
        assert!(format_log_action(ActionEvent::ZoomModifier(true)).is_none());
        assert!(format_log_action(ActionEvent::ZoomModifier(false)).is_none());
    }

    #[test]
    fn sandbox_mode_transition_resets_active_core_state_and_releases_injector() {
        use airbornesis_core::landmarks::{
            INDEX_TIP, MIDDLE_TIP, PINKY_MCP, PINKY_TIP, RING_MCP, RING_TIP, THUMB_IP, THUMB_TIP,
        };

        let mut cfg = AppConfig::default();
        cfg.gestures.smooth_landmarks = false;
        let mut core = CorePipeline::new(cfg.clone());
        let lm = make_open_hand(0.50);
        let _ = core.update(Some(&lm), 1.0 / 60.0);
        let mut zoomed = make_open_hand(0.50);
        zoomed.points[RING_TIP] = zoomed.points[RING_MCP];
        zoomed.points[PINKY_TIP] = zoomed.points[PINKY_MCP];
        zoomed.points[THUMB_IP] = Vec3::new(0.41, 0.56, 0.0);
        zoomed.points[THUMB_TIP] = Vec3::new(0.32, 0.42, 0.0);
        zoomed.points[INDEX_TIP] = Vec3::new(0.44, 0.28, 0.0);
        zoomed.points[MIDDLE_TIP] = Vec3::new(0.55, 0.28, 0.0);
        for _ in 0..8 {
            let _ = core.update(Some(&zoomed), 1.0 / 60.0);
        }
        assert_eq!(core.state(), GestureState::ZoomActive);

        let (bridge, _rx) = RuntimeBridge::new(TelemetrySnapshot::default());
        let inj_stats = Arc::new(InjectorStats::default());
        let injector: Arc<SharedInjector> = Arc::new(Mutex::new(Box::new(SpyInjector {
            stats: Arc::clone(&inj_stats),
        })));
        let mut ws = WorkerState {
            config: cfg.clone(),
            touchpad_sync: TouchpadSwipeSyncStatus::default(),
            vision: None,
            core,
            bridge,
            pause_flag: Arc::new(AtomicBool::new(false)),
            vision_blocked: Arc::new(AtomicBool::new(false)),
            cam_reset_pending: Arc::new(AtomicBool::new(false)),
            pause_wake: Arc::new((Mutex::new(()), Condvar::new())),
            mailbox: Arc::new(LatestFrameMailbox::new()),
            injector,
            cam_params: Arc::new(Mutex::new(CameraParams::from_config(&cfg))),
            cam_generation: Arc::new(AtomicU64::new(0)),
            prev_frame_at: None,
        };

        ws.set_sandbox_mode(true);
        assert_eq!(inj_stats.releases.load(Ordering::Relaxed), 1);
        assert_eq!(ws.core.state(), GestureState::NoHand);
        assert!(ws.bridge.is_sandbox_mode());

        // Returning from sandbox after practicing gestures also resets core cleanly.
        for _ in 0..8 {
            let _ = ws.core.update(Some(&zoomed), 1.0 / 60.0);
        }
        assert_eq!(ws.core.state(), GestureState::ZoomActive);
        ws.set_sandbox_mode(false);
        assert_eq!(ws.core.state(), GestureState::NoHand);
        assert!(!ws.bridge.is_sandbox_mode());
    }
}

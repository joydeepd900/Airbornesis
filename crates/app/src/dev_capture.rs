//! Dev-only dataset capture & preprocessing parity fixture dumper.
//!
//! Enabled strictly via `--features dev-capture`. Never injects OS input.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use airbornesis_core::{AppConfig, LandmarkBackend};
use airbornesis_platform::{CameraFactory, LatestFrameMailbox, NokhwaCameraFactory};
use airbornesis_vision::{
    ACTION_INPUT_SIZE, ACTION_TENSOR_LEN, HAND_INPUT_SIZE, HAND_NET_NUM_KEYPOINTS,
    HAND_NET_SOFT_ARGMAX_RADIUS, HAND_NET_SOFT_ARGMAX_TAU, HAND_TENSOR_LEN, HandNetSession,
    HandRoi, PATH_B_CLASS_NAMES, PATH_B_NUM_CLASSES, PathBActionSession, SimccDecodeMode,
    TrackingMode, VisionPipeline, decode_hand_net_result, softmax_top1, warp_roi_rgb24,
    warp_roi_rgb24_nchw_f32, warp_roi_rgb24_u8,
};
use eframe::egui::{
    self, Color32, ColorImage, Key, Pos2, Rect, Stroke, TextureHandle, TextureOptions, Vec2,
};

pub const DEFAULT_OUTPUT_ROOT: &str = "../airbornesis-ml/storage/raw_crops";
pub const DEFAULT_PARITY_COUNT: usize = 20;
pub const DEFAULT_BENCH_FRAMES: usize = 300;
pub const DEFAULT_PATH_B_MODEL: &str = "../airbornesis-ml/storage/checkpoints/path_b_int8.onnx";
pub const DEFAULT_PATH_B_THREADS: usize = 2;
pub const DEFAULT_PATH_C_MODEL: &str = "../airbornesis-ml/storage/checkpoints/hand_net_int8.onnx";
pub const DEFAULT_PATH_C_THREADS: usize = 2;

const CROP_SIZE: usize = 192;
const CROP_LEN_U8: usize = CROP_SIZE * CROP_SIZE * 3;
const SAVE_INTERVAL: Duration = Duration::from_millis(100);
const PARITY_FRAME_STRIDE: usize = 5;
const NEG_ROI_MIN_FRAC: f32 = 0.25;
const NEG_ROI_MAX_FRAC: f32 = 0.60;

#[derive(Debug, Clone, Copy)]
struct GestureClass {
    key_label: &'static str,
    key: Key,
    name: &'static str,
    is_negative: bool,
}

const GESTURE_CLASSES: [GestureClass; 10] = [
    GestureClass {
        key_label: "1",
        key: Key::Num1,
        name: "open_palm",
        is_negative: false,
    },
    GestureClass {
        key_label: "2",
        key: Key::Num2,
        name: "fist",
        is_negative: false,
    },
    GestureClass {
        key_label: "3",
        key: Key::Num3,
        name: "left_pinch",
        is_negative: false,
    },
    GestureClass {
        key_label: "4",
        key: Key::Num4,
        name: "right_pinch",
        is_negative: false,
    },
    GestureClass {
        key_label: "5",
        key: Key::Num5,
        name: "middle_pinch",
        is_negative: false,
    },
    GestureClass {
        key_label: "6",
        key: Key::Num6,
        name: "scroll",
        is_negative: false,
    },
    GestureClass {
        key_label: "7",
        key: Key::Num7,
        name: "zoom",
        is_negative: false,
    },
    GestureClass {
        key_label: "8",
        key: Key::Num8,
        name: "pinky_swipe",
        is_negative: false,
    },
    GestureClass {
        key_label: "9",
        key: Key::Num9,
        name: "index_swipe",
        is_negative: false,
    },
    GestureClass {
        key_label: "0",
        key: Key::Num0,
        name: "no_hand",
        is_negative: true,
    },
];

struct CaptureSnapshot {
    width: u32,
    height: u32,
    rgb24: Vec<u8>,
    roi: Option<HandRoi>,
    mode: TrackingMode,
    sequence: u64,
}

struct SharedCaptureState {
    latest: Mutex<Option<CaptureSnapshot>>,
    status_error: Mutex<Option<String>>,
}

impl SharedCaptureState {
    fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            status_error: Mutex::new(None),
        }
    }

    fn publish(&self, snap: CaptureSnapshot) {
        let mut guard = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(snap);
    }

    fn take(&self) -> Option<CaptureSnapshot> {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn set_error(&self, msg: String) {
        let mut guard = self.status_error.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(msg);
    }

    fn error(&self) -> Option<String> {
        self.status_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// CLI mode: captures `target_count` parity fixtures directly from the live camera
/// (unmirrored RGB24 frame PNG + HandRoi JSON + exact 224x224x3 NHWC f32 .bin).
pub fn run_parity_capture(
    config: &AppConfig,
    models_dir: &Path,
    target_count: usize,
    out_dir: &Path,
) -> ExitCode {
    if target_count == 0 {
        eprintln!("Nothing to capture (target_count = 0).");
        return ExitCode::SUCCESS;
    }
    if let Err(err) = fs::create_dir_all(out_dir) {
        eprintln!(
            "Failed to create parity fixture dir {}: {err}",
            out_dir.display()
        );
        return ExitCode::from(1);
    }

    let mut vision = match VisionPipeline::load_from_dir(models_dir, config) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Failed to load vision models: {err}");
            return ExitCode::from(1);
        }
    };

    let mut camera = NokhwaCameraFactory.create();
    if let Err(err) = camera.start(
        config.camera.device_index,
        config.camera.preferred_width,
        config.camera.preferred_height,
        config.camera.preferred_fps,
    ) {
        eprintln!("Failed to open camera: {err}");
        return ExitCode::from(1);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let _ = ctrlc::set_handler(move || {
        stop_clone.store(true, Ordering::Release);
    });

    println!(
        "Capturing {target_count} parity fixtures to {} (Ctrl+C to abort)...",
        out_dir.display()
    );
    println!("Hold a hand in view of the camera and vary tilt/distance/pose slightly.");

    let mut tensor_buf = vec![0.0_f32; HAND_TENSOR_LEN];
    let mut saved = 0usize;
    let mut seen_with_roi = 0usize;
    let mut next_idx = next_fixture_index(out_dir);

    while saved < target_count && !stop.load(Ordering::Acquire) {
        let frame = match camera.next_frame() {
            Ok(f) => f,
            Err(err) => {
                eprintln!("Camera frame error: {err}");
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };

        let out = match vision.process_rgb24(&frame.rgb24, frame.width, frame.height, config) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("Vision error: {err}");
                continue;
            }
        };

        let Some(roi) = out.roi else {
            continue;
        };
        seen_with_roi += 1;
        if !seen_with_roi.is_multiple_of(PARITY_FRAME_STRIDE) {
            continue;
        }

        if let Err(err) = write_parity_fixture(
            out_dir,
            next_idx,
            &frame.rgb24,
            frame.width,
            frame.height,
            &roi,
            &mut tensor_buf,
        ) {
            eprintln!("Failed to write fixture_{next_idx:02}: {err}");
            camera.stop();
            return ExitCode::from(1);
        }

        saved += 1;
        println!(
            "[{saved}/{target_count}] Saved fixture_{next_idx:02} ({}x{}, roi=({:.1}, {:.1}, {:.1}, {:.3} rad))",
            frame.width, frame.height, roi.center_x, roi.center_y, roi.size, roi.angle_rad
        );
        next_idx += 1;
    }

    camera.stop();
    if saved < target_count {
        eprintln!("Stopped early after saving {saved}/{target_count} fixtures.");
        return ExitCode::from(1);
    }
    println!("Done. Saved {saved} parity fixtures.");
    ExitCode::SUCCESS
}

/// Live combined pipeline shadow benchmark (no OS input injection):
/// Stage-1 palm/ROI tracking -> 192x192 NCHW warp -> Path B INT8 in Rust `ort`.
pub fn run_path_b_benchmark(
    config: &AppConfig,
    models_dir: &Path,
    path_b_model: &Path,
    target_frames: usize,
    intra_threads: usize,
) -> ExitCode {
    if target_frames == 0 {
        eprintln!("Nothing to benchmark (target_frames = 0).");
        return ExitCode::SUCCESS;
    }

    let mut vision = match VisionPipeline::load_from_dir(models_dir, config) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Failed to load vision models: {err}");
            return ExitCode::from(1);
        }
    };

    let mut action_net =
        match PathBActionSession::load(vision.ort_environment(), path_b_model, intra_threads) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "Failed to load Path B model '{}': {err}",
                    path_b_model.display()
                );
                return ExitCode::from(1);
            }
        };

    let mut camera = NokhwaCameraFactory.create();
    if let Err(err) = camera.start(
        config.camera.device_index,
        config.camera.preferred_width,
        config.camera.preferred_height,
        config.camera.preferred_fps,
    ) {
        eprintln!("Failed to open camera: {err}");
        return ExitCode::from(1);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let _ = ctrlc::set_handler(move || {
        stop_clone.store(true, Ordering::Release);
    });

    println!(
        "Live Path B shadow benchmark: {} frames | model={} | threads={} (Ctrl+C to abort)",
        target_frames,
        path_b_model.display(),
        intra_threads.clamp(1, 16)
    );
    println!("Hold your hand in front of the camera and perform gestures naturally.");

    let mut nchw_buf = vec![0.0_f32; ACTION_TENSOR_LEN];
    let mut stage1_ms = Vec::with_capacity(target_frames);
    let mut warp_ms = Vec::with_capacity(target_frames);
    let mut path_b_ms = Vec::with_capacity(target_frames);
    let mut total_ms = Vec::with_capacity(target_frames);

    let mut measured = 0usize;
    let mut no_roi_frames = 0usize;
    let mut last_print = Instant::now() - Duration::from_secs(1);

    let bench_wall_start = Instant::now();
    let cpu_ticks_start = read_process_cpu_ticks();

    while measured < target_frames && !stop.load(Ordering::Acquire) {
        let frame = match camera.next_frame() {
            Ok(f) => f,
            Err(err) => {
                eprintln!("Camera frame error: {err}");
                std::thread::sleep(Duration::from_millis(30));
                continue;
            }
        };

        let t_frame = Instant::now();
        let out = match vision.process_rgb24(&frame.rgb24, frame.width, frame.height, config) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("Vision error: {err}");
                continue;
            }
        };
        let s1 = t_frame.elapsed().as_secs_f64() * 1000.0;

        let Some(roi) = out.roi else {
            no_roi_frames += 1;
            if last_print.elapsed() >= Duration::from_millis(250) {
                last_print = Instant::now();
                println!(
                    "[{measured:>3}/{target_frames}] no hand ROI (skipped={no_roi_frames}, stage1={s1:.2} ms)"
                );
            }
            continue;
        };

        let t_warp = Instant::now();
        if let Err(err) = warp_roi_rgb24_nchw_f32(
            &frame.rgb24,
            frame.width,
            frame.height,
            &roi,
            ACTION_INPUT_SIZE,
            &mut nchw_buf,
        ) {
            eprintln!("Warp error: {err}");
            continue;
        }
        let w_ms = t_warp.elapsed().as_secs_f64() * 1000.0;

        let t_act = Instant::now();
        let logits = match action_net.run_nchw(&nchw_buf) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("Path B inference error: {err}");
                continue;
            }
        };
        let act_ms = t_act.elapsed().as_secs_f64() * 1000.0;
        let tot = t_frame.elapsed().as_secs_f64() * 1000.0;

        stage1_ms.push(s1);
        warp_ms.push(w_ms);
        path_b_ms.push(act_ms);
        total_ms.push(tot);
        measured += 1;

        if last_print.elapsed() >= Duration::from_millis(120) || measured == target_frames {
            last_print = Instant::now();
            let (cls_idx, conf) = softmax_top1(&logits);
            println!(
                "[{measured:>3}/{target_frames}] {:<12} ({:>5.1}%) | s1={s1:>5.2}ms warp={w_ms:>4.2}ms path_b={act_ms:>4.2}ms total={tot:>5.2}ms",
                PATH_B_CLASS_NAMES[cls_idx],
                conf * 100.0
            );
        }
    }

    let wall_secs = bench_wall_start.elapsed().as_secs_f64();
    let cpu_ticks_end = read_process_cpu_ticks();
    camera.stop();

    if measured == 0 {
        eprintln!("No frames with a detected HandRoi were measured.");
        return ExitCode::from(1);
    }

    let (s1_mean, s1_p95) = mean_and_p95(&mut stage1_ms);
    let (w_mean, w_p95) = mean_and_p95(&mut warp_ms);
    let (pb_mean, pb_p95) = mean_and_p95(&mut path_b_ms);
    let (tot_mean, tot_p95) = mean_and_p95(&mut total_ms);

    println!("\n=== Live Path B Shadow Benchmark Summary ===");
    println!(
        "Measured frames: {measured}/{target_frames} (no-ROI skipped: {no_roi_frames}) | Wall: {wall_secs:.2}s | Eff FPS: {:.1}",
        measured as f64 / wall_secs.max(1e-6)
    );
    println!("{:<20} {:>12} {:>12}", "Stage", "Mean (ms)", "P95 (ms)");
    println!("{}", "-".repeat(46));
    println!("{:<20} {:>12.2} {:>12.2}", "stage1_roi_ms", s1_mean, s1_p95);
    println!("{:<20} {:>12.2} {:>12.2}", "warp_192_ms", w_mean, w_p95);
    println!(
        "{:<20} {:>12.2} {:>12.2}",
        "path_b_int8_ms", pb_mean, pb_p95
    );
    println!("{:<20} {:>12.2} {:>12.2}", "total_ms", tot_mean, tot_p95);
    println!(
        "Latency target (<= 12.0 ms mean): {}",
        if tot_mean <= 12.0 {
            "PASS"
        } else {
            "ABOVE TARGET"
        }
    );

    if let (Some(t0), Some(t1)) = (cpu_ticks_start, cpu_ticks_end) {
        let cpu_secs = (t1.saturating_sub(t0) as f64) / 100.0;
        let single_core_pct = (cpu_secs / wall_secs.max(1e-6)) * 100.0;
        let n_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let system_pct = single_core_pct / n_cores as f64;
        println!(
            "Process CPU: {single_core_pct:.1}% (single-core equiv) | {system_pct:.2}% (of {n_cores} cores) -> target <= 8%: {}",
            if system_pct <= 8.0 {
                "PASS"
            } else {
                "ABOVE TARGET"
            }
        );
    } else {
        println!("Process CPU: unavailable on this platform");
    }

    ExitCode::SUCCESS
}

fn mean_and_p95(values: &mut [f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let p95_idx = ((values.len() - 1) as f64 * 0.95).round() as usize;
    (mean, values[p95_idx.min(values.len() - 1)])
}

fn median_and_p95(values: &mut [f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    let med = if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    };
    let p95_idx = ((values.len() - 1) as f64 * 0.95).round() as usize;
    (med, values[p95_idx.min(values.len() - 1)])
}

const STEADY_WINDOW_FRAMES: usize = 10;
const STEADY_WRIST_SPAN_PX: f32 = 2.0;

#[derive(Default)]
struct FrameTipDeltas {
    prev: Option<((f32, f32), (f32, f32))>,
    thumb: Vec<f64>,
    index: Vec<f64>,
}

impl FrameTipDeltas {
    fn push(&mut self, thumb: (f32, f32), index: (f32, f32)) {
        if let Some((pt, pi)) = self.prev {
            self.thumb
                .push(f64::from((thumb.0 - pt.0).hypot(thumb.1 - pt.1)));
            self.index
                .push(f64::from((index.0 - pi.0).hypot(index.1 - pi.1)));
        }
        self.prev = Some((thumb, index));
    }

    fn break_streak(&mut self) {
        self.prev = None;
    }

    fn summary(&mut self) -> ((f64, f64), (f64, f64), usize) {
        let n = self.thumb.len();
        (
            median_and_p95(&mut self.thumb),
            median_and_p95(&mut self.index),
            n,
        )
    }
}

struct JitterSample {
    wrist: (f32, f32),
    thumb: (f32, f32),
    index: (f32, f32),
}

struct ShadowJitterSummary {
    windows: usize,
    mp: (f64, f64),
    arg: (f64, f64),
    soft: (f64, f64),
}

#[derive(Default)]
struct JitterTracker {
    window: std::collections::VecDeque<JitterSample>,
    thumb_stds: Vec<f64>,
    index_stds: Vec<f64>,
}

impl JitterTracker {
    fn break_streak(&mut self) {
        self.window.clear();
    }

    fn push(&mut self, wrist: (f32, f32), thumb: (f32, f32), index: (f32, f32)) {
        self.window.push_back(JitterSample {
            wrist,
            thumb,
            index,
        });
        if self.window.len() > STEADY_WINDOW_FRAMES {
            let _ = self.window.pop_front();
        }
        if self.window.len() < STEADY_WINDOW_FRAMES
            || !wrist_window_is_steady(&self.window, |s| s.wrist)
        {
            return;
        }
        self.thumb_stds
            .push(window_radial_std(&self.window, |s| s.thumb));
        self.index_stds
            .push(window_radial_std(&self.window, |s| s.index));
    }

    fn summary(&self) -> (f64, f64, usize) {
        let n = self.thumb_stds.len();
        if n == 0 {
            return (0.0, 0.0, 0);
        }
        let t = self.thumb_stds.iter().sum::<f64>() / n as f64;
        let i = self.index_stds.iter().sum::<f64>() / n as f64;
        (t, i, n)
    }
}

struct ShadowJitterSample {
    mp_wrist: (f32, f32),
    mp_thumb: (f32, f32),
    mp_index: (f32, f32),
    arg_thumb: (f32, f32),
    arg_index: (f32, f32),
    soft_thumb: (f32, f32),
    soft_index: (f32, f32),
}

/// Evaluates MediaPipe Lite, HandNet argmax, and HandNet soft-argmax on the exact
/// same 10-frame steady windows defined by shared MediaPipe wrist motion.
#[derive(Default)]
struct ShadowJitterTracker {
    window: std::collections::VecDeque<ShadowJitterSample>,
    mp_thumb_stds: Vec<f64>,
    mp_index_stds: Vec<f64>,
    arg_thumb_stds: Vec<f64>,
    arg_index_stds: Vec<f64>,
    soft_thumb_stds: Vec<f64>,
    soft_index_stds: Vec<f64>,
}

impl ShadowJitterTracker {
    fn break_streak(&mut self) {
        self.window.clear();
    }

    fn push(&mut self, sample: ShadowJitterSample) {
        self.window.push_back(sample);
        if self.window.len() > STEADY_WINDOW_FRAMES {
            let _ = self.window.pop_front();
        }
        if self.window.len() < STEADY_WINDOW_FRAMES
            || !wrist_window_is_steady(&self.window, |s| s.mp_wrist)
        {
            return;
        }
        self.mp_thumb_stds
            .push(window_radial_std(&self.window, |s| s.mp_thumb));
        self.mp_index_stds
            .push(window_radial_std(&self.window, |s| s.mp_index));
        self.arg_thumb_stds
            .push(window_radial_std(&self.window, |s| s.arg_thumb));
        self.arg_index_stds
            .push(window_radial_std(&self.window, |s| s.arg_index));
        self.soft_thumb_stds
            .push(window_radial_std(&self.window, |s| s.soft_thumb));
        self.soft_index_stds
            .push(window_radial_std(&self.window, |s| s.soft_index));
    }

    fn summary(&self) -> ShadowJitterSummary {
        let windows = self.mp_thumb_stds.len();
        let avg = |v: &[f64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        };
        ShadowJitterSummary {
            windows,
            mp: (avg(&self.mp_thumb_stds), avg(&self.mp_index_stds)),
            arg: (avg(&self.arg_thumb_stds), avg(&self.arg_index_stds)),
            soft: (avg(&self.soft_thumb_stds), avg(&self.soft_index_stds)),
        }
    }
}

fn wrist_window_is_steady<T>(
    window: &std::collections::VecDeque<T>,
    get_wrist: impl Fn(&T) -> (f32, f32),
) -> bool {
    let mut wx_min = f32::INFINITY;
    let mut wx_max = f32::NEG_INFINITY;
    let mut wy_min = f32::INFINITY;
    let mut wy_max = f32::NEG_INFINITY;
    for s in window {
        let (wx, wy) = get_wrist(s);
        wx_min = wx_min.min(wx);
        wx_max = wx_max.max(wx);
        wy_min = wy_min.min(wy);
        wy_max = wy_max.max(wy);
    }
    (wx_max - wx_min).hypot(wy_max - wy_min) < STEADY_WRIST_SPAN_PX
}

fn window_radial_std<T>(
    window: &std::collections::VecDeque<T>,
    get_pt: impl Fn(&T) -> (f32, f32),
) -> f64 {
    let n = window.len() as f64;
    let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
    for s in window {
        let (x, y) = get_pt(s);
        sx += f64::from(x);
        sy += f64::from(y);
    }
    let mx = sx / n;
    let my = sy / n;
    let mut var = 0.0_f64;
    for s in window {
        let (x, y) = get_pt(s);
        let dx = f64::from(x) - mx;
        let dy = f64::from(y) - my;
        var += dx * dx + dy * dy;
    }
    (var / n).sqrt()
}

/// Live Path C shadow benchmark (no OS input injection):
/// Runs MediaPipe Lite and `hand_net_int8.onnx` on the exact same live `HandRoi`.
pub fn run_path_c_shadow_benchmark(
    config: &AppConfig,
    models_dir: &Path,
    hand_net_model: &Path,
    target_frames: usize,
    intra_threads: usize,
) -> ExitCode {
    if target_frames == 0 {
        eprintln!("Nothing to benchmark (target_frames = 0).");
        return ExitCode::SUCCESS;
    }
    let mut mp_config = config.clone();
    mp_config.compute.landmark_backend = LandmarkBackend::MediaPipe;
    let mut vision = match VisionPipeline::load_from_dir(models_dir, &mp_config) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Failed to load vision models: {err}");
            return ExitCode::from(1);
        }
    };
    let mut hand_net =
        match HandNetSession::load(vision.ort_environment(), hand_net_model, intra_threads) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "Failed to load HandNet model '{}': {err}",
                    hand_net_model.display()
                );
                return ExitCode::from(1);
            }
        };
    let mut camera = NokhwaCameraFactory.create();
    if let Err(err) = camera.start(
        config.camera.device_index,
        config.camera.preferred_width,
        config.camera.preferred_height,
        config.camera.preferred_fps,
    ) {
        eprintln!("Failed to open camera: {err}");
        return ExitCode::from(1);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let _ = ctrlc::set_handler(move || stop_clone.store(true, Ordering::Release));

    println!(
        "Live Path C SHADOW benchmark: {target_frames} frames | model={} | threads={}",
        hand_net_model.display(),
        intra_threads.clamp(1, 16)
    );
    println!("Hold hand steady for ~2s to sample static fingertip jitter, then vary gestures.");

    let soft_mode = SimccDecodeMode::LocalSoftArgmax {
        radius: HAND_NET_SOFT_ARGMAX_RADIUS,
        tau: HAND_NET_SOFT_ARGMAX_TAU,
    };
    let mut mp_ms = Vec::with_capacity(target_frames);
    let mut hn_ms = Vec::with_capacity(target_frames);
    let mut lm_delta_all = Vec::with_capacity(target_frames * HAND_NET_NUM_KEYPOINTS);
    let mut lm_delta_tip = Vec::with_capacity(target_frames * 5);
    let mut act_counts = [0usize; PATH_B_NUM_CLASSES];
    let mut pres_agree = 0usize;
    let mut hand_agree = 0usize;
    let mut hand_compared = 0usize;
    let mut shadow_jitter = ShadowJitterTracker::default();
    let mut delta_mp = FrameTipDeltas::default();
    let mut delta_arg = FrameTipDeltas::default();
    let mut delta_soft = FrameTipDeltas::default();

    let mut measured = 0usize;
    let mut no_roi_frames = 0usize;
    let mut last_print = Instant::now() - Duration::from_secs(1);
    let wall_start = Instant::now();
    let cpu_start = read_process_cpu_ticks();

    while measured < target_frames && !stop.load(Ordering::Acquire) {
        let frame = match camera.next_frame() {
            Ok(f) => f,
            Err(err) => {
                eprintln!("Camera frame error: {err}");
                std::thread::sleep(Duration::from_millis(30));
                continue;
            }
        };
        let out = match vision.process_rgb24(&frame.rgb24, frame.width, frame.height, config) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("Vision error: {err}");
                continue;
            }
        };
        let Some(roi) = out.roi else {
            no_roi_frames += 1;
            shadow_jitter.break_streak();
            delta_mp.break_streak();
            delta_arg.break_streak();
            delta_soft.break_streak();
            continue;
        };

        let t_hn = Instant::now();
        let hn_soft = match hand_net.estimate_unmirrored(
            &frame.rgb24,
            frame.width,
            frame.height,
            &roi,
            soft_mode,
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("HandNet error: {err}");
                continue;
            }
        };
        let h_ms = t_hn.elapsed().as_secs_f64() * 1000.0;
        let hn_arg = match decode_hand_net_result(
            hand_net.last_raw(),
            &roi,
            frame.width,
            frame.height,
            SimccDecodeMode::Argmax,
        ) {
            Ok(r) => r,
            Err(_) => continue,
        };

        mp_ms.push(f64::from(out.timings.landmark_ms));
        hn_ms.push(h_ms);
        act_counts[hn_soft.action_class] += 1;
        measured += 1;

        let mp_present = out.landmarks.is_some();
        if mp_present == hn_soft.present {
            pres_agree += 1;
        }
        let w_f = frame.width as f32;
        let h_f = frame.height as f32;

        if let Some(mp_lm) = out.landmarks.as_ref() {
            // Undo selfie mirror for unmirrored pixel/handedness comparison with HandNet.
            let mp_right_unmir = if config.camera.mirror_horizontal {
                !mp_lm.is_right_hand
            } else {
                mp_lm.is_right_hand
            };
            if hn_soft.present {
                hand_compared += 1;
                if mp_right_unmir == hn_soft.landmarks.is_right_hand {
                    hand_agree += 1;
                }
                for j in 0..HAND_NET_NUM_KEYPOINTS {
                    let mp_x = if config.camera.mirror_horizontal {
                        (1.0 - mp_lm.points[j].x) * w_f
                    } else {
                        mp_lm.points[j].x * w_f
                    };
                    let mp_y = mp_lm.points[j].y * h_f;
                    let hn_x = hn_soft.landmarks.points[j].x * w_f;
                    let hn_y = hn_soft.landmarks.points[j].y * h_f;
                    let d = f64::from((mp_x - hn_x).hypot(mp_y - hn_y));
                    lm_delta_all.push(d);
                    if matches!(j, 4 | 8 | 12 | 16 | 20) {
                        lm_delta_tip.push(d);
                    }
                }
            }
            let pt_mp = |idx: usize| {
                let x = if config.camera.mirror_horizontal {
                    (1.0 - mp_lm.points[idx].x) * w_f
                } else {
                    mp_lm.points[idx].x * w_f
                };
                (x, mp_lm.points[idx].y * h_f)
            };
            delta_mp.push(pt_mp(4), pt_mp(8));
            if hn_soft.present {
                let p_soft = |idx: usize| {
                    (
                        hn_soft.landmarks.points[idx].x * w_f,
                        hn_soft.landmarks.points[idx].y * h_f,
                    )
                };
                let p_arg = |idx: usize| {
                    (
                        hn_arg.landmarks.points[idx].x * w_f,
                        hn_arg.landmarks.points[idx].y * h_f,
                    )
                };
                delta_arg.push(p_arg(4), p_arg(8));
                delta_soft.push(p_soft(4), p_soft(8));
                shadow_jitter.push(ShadowJitterSample {
                    mp_wrist: pt_mp(0),
                    mp_thumb: pt_mp(4),
                    mp_index: pt_mp(8),
                    arg_thumb: p_arg(4),
                    arg_index: p_arg(8),
                    soft_thumb: p_soft(4),
                    soft_index: p_soft(8),
                });
            } else {
                shadow_jitter.break_streak();
                delta_arg.break_streak();
                delta_soft.break_streak();
            }
        } else {
            shadow_jitter.break_streak();
            delta_mp.break_streak();
            if hn_soft.present {
                let p_soft = |idx: usize| {
                    (
                        hn_soft.landmarks.points[idx].x * w_f,
                        hn_soft.landmarks.points[idx].y * h_f,
                    )
                };
                let p_arg = |idx: usize| {
                    (
                        hn_arg.landmarks.points[idx].x * w_f,
                        hn_arg.landmarks.points[idx].y * h_f,
                    )
                };
                delta_arg.push(p_arg(4), p_arg(8));
                delta_soft.push(p_soft(4), p_soft(8));
            } else {
                delta_arg.break_streak();
                delta_soft.break_streak();
            }
        }

        if last_print.elapsed() >= Duration::from_millis(150) || measured == target_frames {
            last_print = Instant::now();
            println!(
                "[{measured:>3}/{target_frames}] p={:.2} ({}) hand={} | act={:<12}({:>4.0}%) | mp={:>5.2}ms hn={h_ms:>4.2}ms",
                hn_soft.presence_prob,
                if hn_soft.present { "H" } else { "-" },
                if hn_soft.landmarks.is_right_hand {
                    "R"
                } else {
                    "L"
                },
                PATH_B_CLASS_NAMES[hn_soft.action_class],
                hn_soft.action_conf * 100.0,
                out.timings.landmark_ms,
            );
        }
    }

    let wall_secs = wall_start.elapsed().as_secs_f64();
    let cpu_end = read_process_cpu_ticks();
    camera.stop();
    if measured == 0 {
        eprintln!("No frames with a detected HandRoi were measured.");
        return ExitCode::from(1);
    }

    let (mp_mean, mp_p95) = mean_and_p95(&mut mp_ms);
    let (hn_mean, hn_p95) = mean_and_p95(&mut hn_ms);
    let (da_mean, da_p95) = mean_and_p95(&mut lm_delta_all);
    let (dt_mean, dt_p95) = mean_and_p95(&mut lm_delta_tip);
    let sj = shadow_jitter.summary();
    let (win_n, (jm_t, jm_i), (ja_t, ja_i), (js_t, js_i)) = (sj.windows, sj.mp, sj.arg, sj.soft);
    let ((dm_tm, dm_tp), (dm_im, dm_ip), dm_n) = delta_mp.summary();
    let ((da_tm, da_tp), (da_im, da_ip), da_n) = delta_arg.summary();
    let ((ds_tm, ds_tp), (ds_im, ds_ip), ds_n) = delta_soft.summary();

    println!("\n=== Live Path C SHADOW Benchmark Summary ===");
    println!(
        "Frames: {measured}/{target_frames} (no-ROI skipped: {no_roi_frames}) | Wall: {wall_secs:.2}s"
    );
    println!("MediaPipe Lite ms:  mean={mp_mean:.2}  p95={mp_p95:.2}");
    println!("HandNet INT8 ms:    mean={hn_mean:.2}  p95={hn_p95:.2} (includes 192 NCHW warp)");
    println!(
        "Presence agree:     {pres_agree}/{measured} ({:.1}%)",
        pres_agree as f64 / measured as f64 * 100.0
    );
    println!(
        "Handedness agree:   {hand_agree}/{hand_compared} ({:.1}%)",
        hand_agree as f64 / hand_compared.max(1) as f64 * 100.0
    );
    println!(
        "Landmark delta px:  all mean={da_mean:.2} p95={da_p95:.2} | tips mean={dt_mean:.2} p95={dt_p95:.2}"
    );
    println!(
        "Static fingertip jitter (shared MP wrist span < {STEADY_WRIST_SPAN_PX:.1} px over {STEADY_WINDOW_FRAMES} frames, windows={win_n}):"
    );
    println!("  MediaPipe Lite:      thumb={jm_t:.2}px index={jm_i:.2}px");
    println!("  HandNet raw argmax:  thumb={ja_t:.2}px index={ja_i:.2}px");
    println!("  HandNet soft-argmax: thumb={js_t:.2}px index={js_i:.2}px");
    println!("Frame-to-frame tip delta (med/p95 px, all contiguous tracked frames):");
    println!(
        "  MediaPipe Lite (n={dm_n}):      thumb={dm_tm:.2}/{dm_tp:.2}px index={dm_im:.2}/{dm_ip:.2}px"
    );
    println!(
        "  HandNet raw argmax (n={da_n}):  thumb={da_tm:.2}/{da_tp:.2}px index={da_im:.2}/{da_ip:.2}px"
    );
    println!(
        "  HandNet soft-argmax (n={ds_n}): thumb={ds_tm:.2}/{ds_tp:.2}px index={ds_im:.2}/{ds_ip:.2}px"
    );
    print_action_distribution(&act_counts);
    print_cpu_usage(cpu_start, cpu_end, wall_secs);
    ExitCode::SUCCESS
}

/// Live Path C closed-loop benchmark (no OS input injection):
/// Drives Stage-2 and next-frame `HandRoi` updates exclusively from `hand_net_int8.onnx`,
/// falling back to Stage-1 palm detector only when `presence_prob < 0.5` for 3 frames.
pub fn run_path_c_closed_loop_benchmark(
    config: &AppConfig,
    models_dir: &Path,
    hand_net_model: &Path,
    target_frames: usize,
    intra_threads: usize,
) -> ExitCode {
    if target_frames == 0 {
        eprintln!("Nothing to benchmark (target_frames = 0).");
        return ExitCode::SUCCESS;
    }
    let mut mp_config = config.clone();
    mp_config.compute.landmark_backend = LandmarkBackend::MediaPipe;
    let mut vision = match VisionPipeline::load_from_dir(models_dir, &mp_config) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Failed to load vision models: {err}");
            return ExitCode::from(1);
        }
    };
    let mut hand_net =
        match HandNetSession::load(vision.ort_environment(), hand_net_model, intra_threads) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "Failed to load HandNet model '{}': {err}",
                    hand_net_model.display()
                );
                return ExitCode::from(1);
            }
        };
    let mut camera = NokhwaCameraFactory.create();
    if let Err(err) = camera.start(
        config.camera.device_index,
        config.camera.preferred_width,
        config.camera.preferred_height,
        config.camera.preferred_fps,
    ) {
        eprintln!("Failed to open camera: {err}");
        return ExitCode::from(1);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let _ = ctrlc::set_handler(move || stop_clone.store(true, Ordering::Release));

    println!(
        "Live Path C CLOSED-LOOP benchmark: {target_frames} frames | model={} | threads={}",
        hand_net_model.display(),
        intra_threads.clamp(1, 16)
    );

    let soft_mode = SimccDecodeMode::LocalSoftArgmax {
        radius: HAND_NET_SOFT_ARGMAX_RADIUS,
        tau: HAND_NET_SOFT_ARGMAX_TAU,
    };
    let mut prev_roi: Option<HandRoi> = None;
    let mut loss_streak = 0u32;
    let mut redetects = 0usize;
    let mut tracked_frames = 0usize;
    let mut total_ms = Vec::with_capacity(target_frames);
    let mut palm_ms_vec = Vec::new();
    let mut hn_ms_vec = Vec::with_capacity(target_frames);
    let mut act_counts = [0usize; PATH_B_NUM_CLASSES];
    let mut jitter = JitterTracker::default();
    let mut tip_deltas = FrameTipDeltas::default();
    let mut last_print = Instant::now() - Duration::from_secs(1);

    let wall_start = Instant::now();
    let cpu_start = read_process_cpu_ticks();
    let mut processed = 0usize;

    while processed < target_frames && !stop.load(Ordering::Acquire) {
        let frame = match camera.next_frame() {
            Ok(f) => f,
            Err(err) => {
                eprintln!("Camera frame error: {err}");
                std::thread::sleep(Duration::from_millis(30));
                continue;
            }
        };
        let t_tot = Instant::now();
        let (roi, was_search) = if let Some(r) = prev_roi {
            (r, false)
        } else {
            let (det_roi, p_ms) = match vision.detect_palm_roi_filtered(
                &frame.rgb24,
                frame.width,
                frame.height,
                config.camera.crowd_filter,
            ) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Palm detect error: {err}");
                    continue;
                }
            };
            palm_ms_vec.push(f64::from(p_ms));
            redetects += 1;
            let Some(r) = det_roi else {
                processed += 1;
                total_ms.push(t_tot.elapsed().as_secs_f64() * 1000.0);
                continue;
            };
            (r, true)
        };

        let t_hn = Instant::now();
        let res = match hand_net.estimate_unmirrored(
            &frame.rgb24,
            frame.width,
            frame.height,
            &roi,
            soft_mode,
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("HandNet error: {err}");
                continue;
            }
        };
        let h_ms = t_hn.elapsed().as_secs_f64() * 1000.0;
        let tot = t_tot.elapsed().as_secs_f64() * 1000.0;
        hn_ms_vec.push(h_ms);
        total_ms.push(tot);
        processed += 1;

        if res.present {
            loss_streak = 0;
            tracked_frames += 1;
            act_counts[res.action_class] += 1;
            prev_roi = Some(HandRoi::from_landmarks_stabilized(
                &res.landmarks.points,
                frame.width,
                frame.height,
                prev_roi,
            ));
            let w_f = frame.width as f32;
            let h_f = frame.height as f32;
            let pt = |i: usize| {
                (
                    res.landmarks.points[i].x * w_f,
                    res.landmarks.points[i].y * h_f,
                )
            };
            jitter.push(pt(0), pt(4), pt(8));
            tip_deltas.push(pt(4), pt(8));
        } else {
            jitter.break_streak();
            tip_deltas.break_streak();
            loss_streak = loss_streak.saturating_add(1);
            if loss_streak >= 3 || was_search {
                prev_roi = None;
                loss_streak = 0;
            }
        }

        if last_print.elapsed() >= Duration::from_millis(150) || processed == target_frames {
            last_print = Instant::now();
            println!(
                "[{processed:>3}/{target_frames}] {} p={:.2} act={:<12}({:>4.0}%) | hn={h_ms:>4.2}ms tot={tot:>5.2}ms",
                if res.present { "TRACK" } else { "LOSS " },
                res.presence_prob,
                PATH_B_CLASS_NAMES[res.action_class],
                res.action_conf * 100.0,
            );
        }
    }

    let wall_secs = wall_start.elapsed().as_secs_f64();
    let cpu_end = read_process_cpu_ticks();
    camera.stop();
    if processed == 0 {
        eprintln!("No frames processed.");
        return ExitCode::from(1);
    }

    let (tot_mean, tot_p95) = mean_and_p95(&mut total_ms);
    let (hn_mean, hn_p95) = mean_and_p95(&mut hn_ms_vec);
    let (p_mean, p_p95) = mean_and_p95(&mut palm_ms_vec);
    let (jt, ji, jn) = jitter.summary();
    let ((dt_tm, dt_tp), (dt_im, dt_ip), dt_n) = tip_deltas.summary();

    println!("\n=== Live Path C CLOSED-LOOP Benchmark Summary ===");
    println!(
        "Frames: {processed}/{target_frames} | Tracked: {tracked_frames} ({:.1}%) | Palm searches: {redetects} | Wall: {wall_secs:.2}s",
        tracked_frames as f64 / processed as f64 * 100.0
    );
    println!("Stage-1 palm ms:    mean={p_mean:.2}  p95={p_p95:.2}");
    println!("HandNet INT8 ms:    mean={hn_mean:.2}  p95={hn_p95:.2}");
    println!(
        "End-to-end ms:      mean={tot_mean:.2}  p95={tot_p95:.2} -> target <= 12.0 ms: {}",
        if tot_mean <= 12.0 {
            "PASS"
        } else {
            "ABOVE TARGET"
        }
    );
    println!(
        "Static jitter px:   thumb={jt:.2}px index={ji:.2}px (windows={jn}, wrist span < {STEADY_WRIST_SPAN_PX:.1} px / {STEADY_WINDOW_FRAMES} frames)"
    );
    println!(
        "Tip delta med/p95:  thumb={dt_tm:.2}/{dt_tp:.2}px index={dt_im:.2}/{dt_ip:.2}px (n={dt_n})"
    );
    print_action_distribution(&act_counts);
    print_cpu_usage(cpu_start, cpu_end, wall_secs);
    ExitCode::SUCCESS
}

fn print_action_distribution(counts: &[usize; PATH_B_NUM_CLASSES]) {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return;
    }
    print!("Action dist:        ");
    for (idx, &c) in counts.iter().enumerate() {
        if c > 0 {
            print!(
                "{}={} ({:.0}%) ",
                PATH_B_CLASS_NAMES[idx],
                c,
                c as f64 / total as f64 * 100.0
            );
        }
    }
    println!();
}

fn print_cpu_usage(cpu_start: Option<u64>, cpu_end: Option<u64>, wall_secs: f64) {
    if let (Some(t0), Some(t1)) = (cpu_start, cpu_end) {
        let cpu_secs = (t1.saturating_sub(t0) as f64) / 100.0;
        let single_core_pct = (cpu_secs / wall_secs.max(1e-6)) * 100.0;
        let n_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let system_pct = single_core_pct / n_cores as f64;
        println!(
            "Process CPU:        {single_core_pct:.1}% (1-core) | {system_pct:.2}% (of {n_cores} cores) -> target <= 8%: {}",
            if system_pct <= 8.0 {
                "PASS"
            } else {
                "ABOVE TARGET"
            }
        );
    }
}

#[cfg(target_os = "linux")]
fn read_process_cpu_ticks() -> Option<u64> {
    let stat = fs::read_to_string("/proc/self/stat").ok()?;
    let after_comm = stat.rfind(')')? + 1;
    let fields: Vec<&str> = stat[after_comm..].split_whitespace().collect();
    // Fields after ')': 0=state, ..., 11=utime, 12=stime (USER_HZ = 100 on Linux).
    let utime = fields.get(11)?.parse::<u64>().ok()?;
    let stime = fields.get(12)?.parse::<u64>().ok()?;
    Some(utime.saturating_add(stime))
}

#[cfg(not(target_os = "linux"))]
fn read_process_cpu_ticks() -> Option<u64> {
    None
}

/// GUI mode: lightweight `egui` recorder with live camera preview, rotated ROI box,
/// live 192x192 upright crop preview, and single-key gesture labeling hotkeys.
pub fn run_session_capture(
    config: &AppConfig,
    models_dir: &Path,
    session_id: &str,
    output_root: &Path,
) -> ExitCode {
    if session_id.trim().is_empty()
        || session_id.contains('/')
        || session_id.contains('\\')
        || session_id == ".."
        || session_id == "."
        || session_id == "parity_fixtures"
    {
        eprintln!(
            "Invalid session_id '{session_id}': must be a non-empty single path segment and not 'parity_fixtures'."
        );
        return ExitCode::from(1);
    }

    let session_dir = output_root.join(session_id);
    let parity_dir = output_root.join("parity_fixtures");
    if let Err(err) = fs::create_dir_all(&session_dir) {
        eprintln!(
            "Failed to create session dir {}: {err}",
            session_dir.display()
        );
        return ExitCode::from(1);
    }

    let labels_path = session_dir.join("labels.jsonl");
    let next_frame_idx = next_session_frame_idx(&labels_path);
    let labels_file = match OpenOptions::new()
        .create(true)
        .append(true)
        .open(&labels_path)
    {
        Ok(f) => BufWriter::new(f),
        Err(err) => {
            eprintln!("Failed to open {}: {err}", labels_path.display());
            return ExitCode::from(1);
        }
    };

    let vision = match VisionPipeline::load_from_dir(models_dir, config) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Failed to load vision models: {err}");
            return ExitCode::from(1);
        }
    };

    let stop = Arc::new(AtomicBool::new(false));
    let mailbox = Arc::new(LatestFrameMailbox::new());
    let shared = Arc::new(SharedCaptureState::new());

    let cam_thread = spawn_camera_thread(
        config.clone(),
        Arc::clone(&stop),
        Arc::clone(&mailbox),
        Arc::clone(&shared),
    );
    let vis_thread = spawn_vision_thread(
        config.clone(),
        vision,
        Arc::clone(&stop),
        Arc::clone(&mailbox),
        Arc::clone(&shared),
    );

    let app = DevCaptureApp {
        session_id: session_id.to_string(),
        session_dir,
        parity_dir,
        labels_file,
        mirror_display: config.camera.mirror_horizontal,
        shared,
        current_class_idx: 0,
        recording: false,
        next_frame_idx,
        total_saved: next_frame_idx.saturating_sub(1),
        class_counts: [0usize; GESTURE_CLASSES.len()],
        parity_saved: 0,
        last_saved_at: None,
        last_seen_seq: 0,
        status_message: "Paused — press Space to start recording".to_string(),
        rng_state: seed_rng(),
        last_snapshot: None,
        active_crop_roi: None,
        active_roi_is_synthetic: false,
        crop_u8_buf: vec![0u8; CROP_LEN_U8],
        parity_f32_buf: vec![0.0_f32; HAND_TENSOR_LEN],
        display_rgb_buf: Vec::new(),
        cam_tex: None,
        crop_tex: None,
    };

    let viewport = egui::ViewportBuilder::default()
        .with_inner_size([960.0, 600.0])
        .with_min_inner_size([820.0, 520.0])
        .with_title(format!("Airbornesis Dev Capture — {session_id}"));
    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    let gui_res = eframe::run_native(
        "Airbornesis Dev Capture",
        options,
        Box::new(move |_cc| Ok(Box::new(app))),
    );

    stop.store(true, Ordering::Release);
    mailbox.close();
    join_quiet(cam_thread);
    join_quiet(vis_thread);

    if let Err(err) = gui_res {
        eprintln!("Dev capture window error: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn spawn_camera_thread(
    config: AppConfig,
    stop: Arc<AtomicBool>,
    mailbox: Arc<LatestFrameMailbox>,
    shared: Arc<SharedCaptureState>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut camera = NokhwaCameraFactory.create();
        if let Err(err) = camera.start(
            config.camera.device_index,
            config.camera.preferred_width,
            config.camera.preferred_height,
            config.camera.preferred_fps,
        ) {
            shared.set_error(format!("Camera open failed: {err}"));
            return;
        }
        while !stop.load(Ordering::Acquire) {
            match camera.next_frame() {
                Ok(frame) => mailbox.publish(frame),
                Err(err) => {
                    shared.set_error(format!("Camera error: {err}"));
                    std::thread::sleep(Duration::from_millis(80));
                }
            }
        }
        camera.stop();
    })
}

fn spawn_vision_thread(
    config: AppConfig,
    mut vision: VisionPipeline,
    stop: Arc<AtomicBool>,
    mailbox: Arc<LatestFrameMailbox>,
    shared: Arc<SharedCaptureState>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            let Some(frame) = mailbox.take_wait(Duration::from_millis(50)) else {
                continue;
            };
            match vision.process_rgb24(&frame.rgb24, frame.width, frame.height, &config) {
                Ok(out) => {
                    shared.publish(CaptureSnapshot {
                        width: frame.width,
                        height: frame.height,
                        rgb24: frame.rgb24,
                        roi: out.roi,
                        mode: out.timings.mode,
                        sequence: frame.sequence,
                    });
                }
                Err(err) => {
                    shared.set_error(format!("Vision error: {err}"));
                }
            }
        }
    })
}

fn join_quiet(handle: JoinHandle<()>) {
    let _ = handle.join();
}

struct DevCaptureApp {
    session_id: String,
    session_dir: PathBuf,
    parity_dir: PathBuf,
    labels_file: BufWriter<File>,
    mirror_display: bool,
    shared: Arc<SharedCaptureState>,
    current_class_idx: usize,
    recording: bool,
    next_frame_idx: usize,
    total_saved: usize,
    class_counts: [usize; GESTURE_CLASSES.len()],
    parity_saved: usize,
    last_saved_at: Option<Instant>,
    last_seen_seq: u64,
    status_message: String,
    rng_state: u64,
    last_snapshot: Option<CaptureSnapshot>,
    active_crop_roi: Option<HandRoi>,
    active_roi_is_synthetic: bool,
    crop_u8_buf: Vec<u8>,
    parity_f32_buf: Vec<f32>,
    display_rgb_buf: Vec<u8>,
    cam_tex: Option<TextureHandle>,
    crop_tex: Option<TextureHandle>,
}

impl DevCaptureApp {
    fn active_class(&self) -> GestureClass {
        GESTURE_CLASSES[self.current_class_idx]
    }

    fn handle_hotkeys(&mut self, ctx: &egui::Context) {
        let mut dump_parity = false;
        let mut should_quit = false;

        ctx.input(|input| {
            for (idx, cls) in GESTURE_CLASSES.iter().enumerate() {
                if input.key_pressed(cls.key) {
                    self.current_class_idx = idx;
                    self.status_message = format!("Selected [{}] {}", cls.key_label, cls.name);
                }
            }
            if input.key_pressed(Key::Space) {
                self.recording = !self.recording;
                self.last_saved_at = None;
                self.status_message = if self.recording {
                    format!("Recording {}", self.active_class().name)
                } else {
                    "Paused".to_string()
                };
            }
            if input.key_pressed(Key::P) {
                dump_parity = true;
            }
            if input.key_pressed(Key::Q) || input.key_pressed(Key::Escape) {
                should_quit = true;
            }
        });

        if dump_parity {
            self.dump_single_parity_fixture();
        }
        if should_quit {
            let _ = self.labels_file.flush();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn dump_single_parity_fixture(&mut self) {
        let Some(snap) = self.last_snapshot.as_ref() else {
            self.status_message = "No camera frame yet".to_string();
            return;
        };
        let Some(roi) = snap.roi else {
            self.status_message = "Parity skipped: no HandRoi detected".to_string();
            return;
        };
        if let Err(err) = fs::create_dir_all(&self.parity_dir) {
            self.status_message = format!("Parity dir error: {err}");
            return;
        }
        let idx = next_fixture_index(&self.parity_dir);
        match write_parity_fixture(
            &self.parity_dir,
            idx,
            &snap.rgb24,
            snap.width,
            snap.height,
            &roi,
            &mut self.parity_f32_buf,
        ) {
            Ok(()) => {
                self.parity_saved += 1;
                self.status_message = format!("Dumped fixture_{idx:02} to parity_fixtures/");
            }
            Err(err) => {
                self.status_message = format!("Parity write error: {err}");
            }
        }
    }

    fn maybe_process_frame(&mut self, ctx: &egui::Context) {
        let new_snap = self.shared.take();
        let is_new_frame = new_snap.is_some();
        if let Some(snap) = new_snap {
            self.last_seen_seq = snap.sequence;
            self.last_snapshot = Some(snap);
        }

        let Some(snap) = self.last_snapshot.as_ref() else {
            return;
        };

        let cls = self.active_class();
        let now = Instant::now();
        let save_due = self.recording
            && is_new_frame
            && self
                .last_saved_at
                .is_none_or(|t| now.saturating_duration_since(t) >= SAVE_INTERVAL);

        // Determine ROI for crop preview & optional save.
        let (effective_roi, is_synthetic) = match snap.roi {
            Some(r) => (Some(r), false),
            None if cls.is_negative => {
                if save_due || !self.active_roi_is_synthetic || self.active_crop_roi.is_none() {
                    (
                        Some(sample_negative_roi(
                            snap.width,
                            snap.height,
                            &mut self.rng_state,
                        )),
                        true,
                    )
                } else {
                    (self.active_crop_roi, true)
                }
            }
            None => (None, false),
        };
        self.active_crop_roi = effective_roi;
        self.active_roi_is_synthetic = is_synthetic;

        if let Some(roi) = effective_roi
            && let Err(err) = warp_roi_rgb24_u8(
                &snap.rgb24,
                snap.width,
                snap.height,
                &roi,
                CROP_SIZE,
                &mut self.crop_u8_buf,
            )
        {
            self.status_message = format!("Crop warp error: {err}");
            return;
        }

        if save_due {
            if let Some(roi) = effective_roi {
                let frame_idx = self.next_frame_idx;
                let png_path = self.session_dir.join(format!("frame_{frame_idx:06}.png"));
                match write_rgb_png(
                    &png_path,
                    CROP_SIZE as u32,
                    CROP_SIZE as u32,
                    &self.crop_u8_buf,
                )
                .and_then(|()| {
                    append_label_jsonl(
                        &mut self.labels_file,
                        &self.session_id,
                        frame_idx,
                        cls.name,
                        &roi,
                    )
                }) {
                    Ok(()) => {
                        self.next_frame_idx += 1;
                        self.total_saved += 1;
                        self.class_counts[self.current_class_idx] += 1;
                        self.last_saved_at = Some(now);
                        self.status_message =
                            format!("Saved frame_{frame_idx:06}.png ({})", cls.name);
                    }
                    Err(err) => {
                        self.status_message = format!("Save error: {err}");
                    }
                }
            } else {
                self.status_message = format!("Waiting for hand ROI ({})", cls.name);
            }
        }

        if is_new_frame {
            let pixels = if self.mirror_display {
                mirror_rgb24_into(
                    &snap.rgb24,
                    snap.width,
                    snap.height,
                    &mut self.display_rgb_buf,
                );
                self.display_rgb_buf.as_slice()
            } else {
                snap.rgb24.as_slice()
            };
            let cam_img = ColorImage::from_rgb([snap.width as usize, snap.height as usize], pixels);
            match self.cam_tex.as_mut() {
                Some(tex) => tex.set(cam_img, TextureOptions::LINEAR),
                None => {
                    self.cam_tex =
                        Some(ctx.load_texture("dev_capture_cam", cam_img, TextureOptions::LINEAR));
                }
            }

            if effective_roi.is_some() {
                let crop_img = ColorImage::from_rgb([CROP_SIZE, CROP_SIZE], &self.crop_u8_buf);
                match self.crop_tex.as_mut() {
                    Some(tex) => tex.set(crop_img, TextureOptions::LINEAR),
                    None => {
                        self.crop_tex = Some(ctx.load_texture(
                            "dev_capture_crop",
                            crop_img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
            }
        }
    }

    fn render_camera_pane(&self, ui: &mut egui::Ui, size: Vec2) {
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, Color32::from_rgb(18, 18, 22));

        let (Some(tex), Some(snap)) = (self.cam_tex.as_ref(), self.last_snapshot.as_ref()) else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                self.shared
                    .error()
                    .unwrap_or_else(|| "Waiting for camera frame...".to_string()),
                egui::FontId::proportional(14.0),
                Color32::LIGHT_GRAY,
            );
            return;
        };

        let src_w = snap.width as f32;
        let src_h = snap.height as f32;
        let scale = (rect.width() / src_w).min(rect.height() / src_h);
        let draw_w = src_w * scale;
        let draw_h = src_h * scale;
        let draw_rect = Rect::from_center_size(rect.center(), Vec2::new(draw_w, draw_h));
        painter.image(
            tex.id(),
            draw_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        if let Some(roi) = self.active_crop_roi {
            let color = if snap.roi.is_some() {
                Color32::from_rgb(76, 217, 100)
            } else {
                Color32::from_rgb(255, 193, 7)
            };
            let n = HAND_INPUT_SIZE as f32;
            let corners = [
                roi.unproject_pixel(0.0, 0.0),
                roi.unproject_pixel(n, 0.0),
                roi.unproject_pixel(n, n),
                roi.unproject_pixel(0.0, n),
            ];
            let pts: Vec<Pos2> = corners
                .iter()
                .map(|p| {
                    let px = if self.mirror_display {
                        src_w - p.x
                    } else {
                        p.x
                    };
                    Pos2::new(draw_rect.left() + px * scale, draw_rect.top() + p.y * scale)
                })
                .collect();
            let stroke = Stroke::new(2.0, color);
            for i in 0..4 {
                painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
            }
        }

        let badge = if self.recording {
            ("RECORDING", Color32::from_rgb(220, 53, 69))
        } else {
            ("PAUSED", Color32::from_rgb(108, 117, 125))
        };
        let badge_pos = draw_rect.left_top() + Vec2::new(12.0, 12.0);
        let badge_rect = Rect::from_min_size(badge_pos, Vec2::new(104.0, 24.0));
        painter.rect_filled(badge_rect, 4.0, badge.1);
        painter.text(
            badge_rect.center(),
            egui::Align2::CENTER_CENTER,
            badge.0,
            egui::FontId::monospace(12.0),
            Color32::WHITE,
        );

        let mode_text = match snap.mode {
            TrackingMode::Searching => "Searching",
            TrackingMode::Tracking => "Tracking",
        };
        painter.text(
            draw_rect.right_top() + Vec2::new(-12.0, 14.0),
            egui::Align2::RIGHT_TOP,
            mode_text,
            egui::FontId::monospace(12.0),
            Color32::WHITE,
        );
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.heading(format!("Session: {}", self.session_id));
        ui.label(format!(
            "Saved: {} | Parity: {}",
            self.total_saved, self.parity_saved
        ));
        ui.add_space(6.0);

        ui.label("Live 192×192 upright RGB crop:");
        let crop_size = Vec2::splat(CROP_SIZE as f32);
        let (crop_rect, _) = ui.allocate_exact_size(crop_size, egui::Sense::hover());
        let painter = ui.painter_at(crop_rect);
        painter.rect_filled(crop_rect, 4.0, Color32::from_rgb(18, 18, 22));
        if let (Some(tex), Some(_)) = (self.crop_tex.as_ref(), self.active_crop_roi.as_ref()) {
            painter.image(
                tex.id(),
                crop_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.text(
                crop_rect.center(),
                egui::Align2::CENTER_CENTER,
                "No ROI",
                egui::FontId::monospace(12.0),
                Color32::GRAY,
            );
        }

        ui.add_space(8.0);
        ui.separator();
        ui.label("Labels (keys 1–9, 0):");
        for (idx, cls) in GESTURE_CLASSES.iter().enumerate() {
            let selected = idx == self.current_class_idx;
            let count = self.class_counts[idx];
            let text = format!("[{}] {:<13} ({count})", cls.key_label, cls.name);
            if ui
                .selectable_label(selected, egui::RichText::new(text).monospace())
                .clicked()
            {
                self.current_class_idx = idx;
                self.status_message = format!("Selected [{}] {}", cls.key_label, cls.name);
            }
        }

        ui.add_space(8.0);
        ui.separator();
        ui.horizontal(|ui| {
            let toggle_text = if self.recording {
                "Pause (Space)"
            } else {
                "Record (Space)"
            };
            if ui.button(toggle_text).clicked() {
                self.recording = !self.recording;
                self.last_saved_at = None;
            }
            if ui.button("Parity (P)").clicked() {
                self.dump_single_parity_fixture();
            }
        });
        ui.label(
            egui::RichText::new("Q / Esc: quit  •  10 Hz save cap")
                .small()
                .color(Color32::GRAY),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(&self.status_message)
                .small()
                .monospace(),
        );
    }
}

impl eframe::App for DevCaptureApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_hotkeys(&ctx);
        self.maybe_process_frame(&ctx);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal_top(|ui| {
                let total_w = ui.available_width();
                let total_h = ui.available_height().max(320.0);
                let sidebar_w = 260.0;
                let cam_w = (total_w - sidebar_w - 16.0).max(320.0);

                self.render_camera_pane(ui, Vec2::new(cam_w, total_h));
                ui.add_space(8.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(sidebar_w, total_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| self.render_sidebar(ui),
                );
            });
        });

        ctx.request_repaint_after(Duration::from_millis(33));
    }
}

impl Drop for DevCaptureApp {
    fn drop(&mut self) {
        let _ = self.labels_file.flush();
    }
}

fn seed_rng() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    if nanos == 0 {
        0xDEAD_BEEF_CAFE_BABE
    } else {
        nanos
    }
}

fn next_u01(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

fn sample_negative_roi(width: u32, height: u32, rng_state: &mut u64) -> HandRoi {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let min_dim = w.min(h);
    let size =
        min_dim * (NEG_ROI_MIN_FRAC + (NEG_ROI_MAX_FRAC - NEG_ROI_MIN_FRAC) * next_u01(rng_state));
    let half = 0.5 * size;
    let max_cx = (w - half).max(half);
    let max_cy = (h - half).max(half);
    let center_x = half + (max_cx - half) * next_u01(rng_state);
    let center_y = half + (max_cy - half) * next_u01(rng_state);
    HandRoi {
        center_x,
        center_y,
        size,
        angle_rad: 0.0,
    }
}

fn mirror_rgb24_into(src: &[u8], width: u32, height: u32, dst: &mut Vec<u8>) {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w * 3;
    dst.resize(row_bytes * h, 0);
    for y in 0..h {
        let src_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..w {
            let si = x * 3;
            let di = (w - 1 - x) * 3;
            dst_row[di] = src_row[si];
            dst_row[di + 1] = src_row[si + 1];
            dst_row[di + 2] = src_row[si + 2];
        }
    }
}

fn next_fixture_index(dir: &Path) -> usize {
    for i in 0..10_000usize {
        if !dir.join(format!("fixture_{i:02}.bin")).exists() {
            return i;
        }
    }
    0
}

fn next_session_frame_idx(labels_path: &Path) -> usize {
    let Ok(file) = File::open(labels_path) else {
        return 1;
    };
    let mut max_idx = 0usize;
    let mut line_count = 0usize;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_count += 1;
        if let Some(idx) = parse_frame_idx_field(trimmed) {
            max_idx = max_idx.max(idx);
        }
    }
    max_idx.max(line_count) + 1
}

fn parse_frame_idx_field(line: &str) -> Option<usize> {
    let key = "\"frame_idx\":";
    let start = line.find(key)? + key.len();
    let rest = line[start..].trim_start();
    let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return None;
    }
    rest[..digits_len].parse::<usize>().ok()
}

fn write_parity_fixture(
    dir: &Path,
    idx: usize,
    rgb: &[u8],
    width: u32,
    height: u32,
    roi: &HandRoi,
    tensor_buf: &mut [f32],
) -> Result<(), String> {
    warp_roi_rgb24(rgb, width, height, roi, tensor_buf).map_err(|e| e.to_string())?;

    let stem = format!("fixture_{idx:02}");
    let png_path = dir.join(format!("{stem}.png"));
    let json_path = dir.join(format!("{stem}.json"));
    let bin_path = dir.join(format!("{stem}.bin"));

    write_rgb_png(&png_path, width, height, rgb)?;
    write_f32_le_bin(&bin_path, tensor_buf)?;

    let json = format!(
        "{{\"width\":{width},\"height\":{height},\"crop_size\":{HAND_INPUT_SIZE},\"layout\":\"NHWC\",\"roi\":{{\"center_x\":{},\"center_y\":{},\"size\":{},\"angle_rad\":{}}}}}\n",
        roi.center_x, roi.center_y, roi.size, roi.angle_rad
    );
    fs::write(&json_path, json).map_err(|e| format!("write {}: {e}", json_path.display()))?;
    Ok(())
}

fn append_label_jsonl(
    writer: &mut BufWriter<File>,
    session_id: &str,
    frame_idx: usize,
    label: &str,
    roi: &HandRoi,
) -> Result<(), String> {
    let escaped_session = json_escape(session_id);
    let escaped_label = json_escape(label);
    writeln!(
        writer,
        "{{\"session_id\":\"{escaped_session}\",\"frame_idx\":{frame_idx},\"label\":\"{escaped_label}\",\"roi\":{{\"center_x\":{},\"center_y\":{},\"size\":{},\"angle_rad\":{}}}}}",
        roi.center_x, roi.center_y, roi.size, roi.angle_rad
    )
    .map_err(|e| format!("write labels.jsonl: {e}"))?;
    writer
        .flush()
        .map_err(|e| format!("flush labels.jsonl: {e}"))?;
    Ok(())
}

fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("png header {}: {e}", path.display()))?;
    png_writer
        .write_image_data(rgb)
        .map_err(|e| format!("png data {}: {e}", path.display()))?;
    Ok(())
}

fn write_f32_le_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for &val in data {
        writer
            .write_all(&val.to_le_bytes())
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    writer
        .flush()
        .map_err(|e| format!("flush {}: {e}", path.display()))?;
    Ok(())
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_negative_roi_stays_in_frame_and_hand_sized() {
        let mut rng = 42u64;
        for _ in 0..200 {
            let roi = sample_negative_roi(640, 480, &mut rng);
            assert!((0.25 * 480.0..=0.60 * 480.0).contains(&roi.size));
            let half = 0.5 * roi.size;
            assert!(roi.center_x >= half - 1e-3 && roi.center_x <= 640.0 - half + 1e-3);
            assert!(roi.center_y >= half - 1e-3 && roi.center_y <= 480.0 - half + 1e-3);
            assert_eq!(roi.angle_rad, 0.0);
        }
    }

    #[test]
    fn json_escape_handles_special_chars() {
        assert_eq!(json_escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }

    #[test]
    fn next_session_frame_idx_avoids_overwrite_after_pruning() {
        let dir =
            std::env::temp_dir().join(format!("airbornesis_frame_idx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("labels.jsonl");
        fs::write(
            &path,
            "{\"session_id\":\"s1\",\"frame_idx\":2,\"label\":\"open_palm\",\"roi\":{}}\n\
             {\"session_id\":\"s1\",\"frame_idx\":15,\"label\":\"fist\",\"roi\":{}}\n",
        )
        .expect("write labels");
        assert_eq!(next_session_frame_idx(&path), 16);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_parity_fixture_produces_valid_triad() {
        let dir =
            std::env::temp_dir().join(format!("airbornesis_parity_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        let w = 64u32;
        let h = 48u32;
        let rgb = vec![128u8; (w * h * 3) as usize];
        let roi = HandRoi {
            center_x: 32.0,
            center_y: 24.0,
            size: 32.0,
            angle_rad: 0.25,
        };
        let mut tensor = vec![0.0_f32; HAND_TENSOR_LEN];
        write_parity_fixture(&dir, 0, &rgb, w, h, &roi, &mut tensor).expect("write fixture");

        assert!(dir.join("fixture_00.png").is_file());
        let json = fs::read_to_string(dir.join("fixture_00.json")).expect("read json");
        assert!(json.contains("\"crop_size\":224"));
        assert!(json.contains("\"layout\":\"NHWC\""));
        let bin_len = fs::metadata(dir.join("fixture_00.bin"))
            .expect("stat bin")
            .len();
        assert_eq!(bin_len, (HAND_TENSOR_LEN * 4) as u64);

        let _ = fs::remove_dir_all(&dir);
    }
}

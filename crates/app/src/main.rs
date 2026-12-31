#![forbid(unsafe_code)]
#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

#[cfg(feature = "dev-capture")]
mod dev_capture;
mod doctor;
mod runtime;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use airbornesis_core::{AppConfig, RuntimeStatus};
use directories::ProjectDirs;
use runtime::{ControllerRuntime, RuntimeDeps};

struct CliOptions {
    headless: bool,
    doctor: bool,
    config_path: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    show_help: bool,
    #[cfg(feature = "dev-capture")]
    capture_parity: Option<usize>,
    #[cfg(feature = "dev-capture")]
    capture_session: Option<String>,
    #[cfg(feature = "dev-capture")]
    output_dir: Option<PathBuf>,
    #[cfg(feature = "dev-capture")]
    bench_path_b_frames: Option<usize>,
    #[cfg(feature = "dev-capture")]
    path_b_model: Option<PathBuf>,
    #[cfg(feature = "dev-capture")]
    path_b_threads: usize,
    #[cfg(feature = "dev-capture")]
    bench_path_c_mode: Option<String>,
    #[cfg(feature = "dev-capture")]
    bench_path_c_frames: usize,
    #[cfg(feature = "dev-capture")]
    path_c_model: Option<PathBuf>,
    #[cfg(feature = "dev-capture")]
    path_c_threads: usize,
}

fn parse_cli() -> CliOptions {
    let mut opts = CliOptions {
        headless: false,
        doctor: false,
        config_path: None,
        models_dir: None,
        show_help: false,
        #[cfg(feature = "dev-capture")]
        capture_parity: None,
        #[cfg(feature = "dev-capture")]
        capture_session: None,
        #[cfg(feature = "dev-capture")]
        output_dir: None,
        #[cfg(feature = "dev-capture")]
        bench_path_b_frames: None,
        #[cfg(feature = "dev-capture")]
        path_b_model: None,
        #[cfg(feature = "dev-capture")]
        path_b_threads: dev_capture::DEFAULT_PATH_B_THREADS,
        #[cfg(feature = "dev-capture")]
        bench_path_c_mode: None,
        #[cfg(feature = "dev-capture")]
        bench_path_c_frames: dev_capture::DEFAULT_BENCH_FRAMES,
        #[cfg(feature = "dev-capture")]
        path_c_model: None,
        #[cfg(feature = "dev-capture")]
        path_c_threads: dev_capture::DEFAULT_PATH_C_THREADS,
    };
    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--doctor" | "doctor" => opts.doctor = true,
            "--help" | "-h" => opts.show_help = true,
            "--config" => {
                opts.config_path = args.next().map(PathBuf::from);
            }
            "--models-dir" => {
                opts.models_dir = args.next().map(PathBuf::from);
            }
            #[cfg(feature = "dev-capture")]
            "--dev-capture-parity" => {
                let count = match args.peek().and_then(|s| s.parse::<usize>().ok()) {
                    Some(n) => {
                        let _ = args.next();
                        n
                    }
                    None => dev_capture::DEFAULT_PARITY_COUNT,
                };
                opts.capture_parity = Some(count);
            }
            #[cfg(feature = "dev-capture")]
            "--dev-capture-session" => {
                opts.capture_session = args.next();
            }
            #[cfg(feature = "dev-capture")]
            "--output-dir" => {
                opts.output_dir = args.next().map(PathBuf::from);
            }
            #[cfg(feature = "dev-capture")]
            "--dev-bench-path-b" => {
                let frames = match args.peek().and_then(|s| s.parse::<usize>().ok()) {
                    Some(n) => {
                        let _ = args.next();
                        n
                    }
                    None => dev_capture::DEFAULT_BENCH_FRAMES,
                };
                opts.bench_path_b_frames = Some(frames);
            }
            #[cfg(feature = "dev-capture")]
            "--path-b-model" => {
                opts.path_b_model = args.next().map(PathBuf::from);
            }
            #[cfg(feature = "dev-capture")]
            "--path-b-threads" => {
                if let Some(n) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    opts.path_b_threads = n;
                }
            }
            #[cfg(feature = "dev-capture")]
            "--dev-bench-path-c" => {
                let mode = args.next().unwrap_or_else(|| "shadow".to_string());
                opts.bench_path_c_mode = Some(mode);
                if let Some(n) = args.peek().and_then(|s| s.parse::<usize>().ok()) {
                    let _ = args.next();
                    opts.bench_path_c_frames = n;
                }
            }
            #[cfg(feature = "dev-capture")]
            "--path-c-model" => {
                opts.path_c_model = args.next().map(PathBuf::from);
            }
            #[cfg(feature = "dev-capture")]
            "--path-c-threads" => {
                if let Some(n) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    opts.path_c_threads = n;
                }
            }
            _ => {}
        }
    }
    opts
}

fn default_config_path() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("", "", "Airbornesis") {
        return proj.config_dir().join("config.toml");
    }
    PathBuf::from("config.toml")
}

fn resolve_models_dir(cli_override: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = cli_override {
        return dir;
    }
    let cwd_models = PathBuf::from("assets").join("models");
    if cwd_models.is_dir() {
        return cwd_models;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let beside_exe = parent.join("assets").join("models");
        if beside_exe.is_dir() {
            return beside_exe;
        }
    }
    if let Some(proj) = ProjectDirs::from("", "", "Airbornesis") {
        let data_models = proj.data_local_dir().join("models");
        if data_models.is_dir() {
            return data_models;
        }
    }
    cwd_models
}

fn main() -> ExitCode {
    let opts = parse_cli();
    if opts.show_help || opts.doctor || opts.headless {
        airbornesis_platform::attach_parent_console_if_needed();
    }
    if opts.show_help {
        #[cfg(feature = "dev-capture")]
        println!(
            "Airbornesis — spatial hand-pointer & gesture controller\n\
             Usage: Airbornesis [--doctor] [--headless] [--config <path>] [--models-dir <dir>]\n\
             \n\
             Dev Capture (--features dev-capture):\n\
               --dev-capture-parity [count]       Dump raw PNG + HandRoi JSON + 224x224x3 NHWC f32 .bin (default 20)\n\
               --dev-capture-session <session_id> Open egui crop recorder (192x192 PNGs + labels.jsonl)\n\
               --dev-bench-path-b [frames]        Live shadow benchmark of Stage-1 + 192x192 NCHW + Path B INT8 (default 300)\n\
               --path-b-model <path>              Override Path B ONNX path\n\
               --path-b-threads <n>               ORT intra-op threads for Path B bench (default 2)\n\
               --dev-bench-path-c <mode> [frames] Live A/B benchmark: mode=shadow|closed-loop (default 300)\n\
               --path-c-model <path>              Override HandNet ONNX path\n\
               --path-c-threads <n>               ORT intra-op threads for Path C bench (default 2)\n\
               --output-dir <path>                Override output root (default: ../airbornesis-ml/storage/raw_crops)"
        );
        #[cfg(not(feature = "dev-capture"))]
        println!(
            "Airbornesis — spatial hand-pointer & gesture controller\n\
             Usage: Airbornesis [--doctor] [--headless] [--config <path>] [--models-dir <dir>]"
        );
        return ExitCode::SUCCESS;
    }

    let config_path = opts.config_path.unwrap_or_else(default_config_path);
    let models_dir = resolve_models_dir(opts.models_dir);
    if opts.doctor {
        return doctor::run_doctor(&config_path, &models_dir);
    }
    let config = match AppConfig::load_or_default(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("Warning: failed to load config ({err}); using defaults.");
            AppConfig::default()
        }
    };

    #[cfg(feature = "dev-capture")]
    {
        let output_root = opts
            .output_dir
            .unwrap_or_else(|| PathBuf::from(dev_capture::DEFAULT_OUTPUT_ROOT));
        if let Some(count) = opts.capture_parity {
            let parity_dir = output_root.join("parity_fixtures");
            return dev_capture::run_parity_capture(&config, &models_dir, count, &parity_dir);
        }
        if let Some(session_id) = opts.capture_session {
            return dev_capture::run_session_capture(
                &config,
                &models_dir,
                &session_id,
                &output_root,
            );
        }
        if let Some(frames) = opts.bench_path_b_frames {
            let model_path = opts
                .path_b_model
                .unwrap_or_else(|| PathBuf::from(dev_capture::DEFAULT_PATH_B_MODEL));
            return dev_capture::run_path_b_benchmark(
                &config,
                &models_dir,
                &model_path,
                frames,
                opts.path_b_threads,
            );
        }
        if let Some(mode) = opts.bench_path_c_mode {
            let model_path = opts
                .path_c_model
                .unwrap_or_else(|| PathBuf::from(dev_capture::DEFAULT_PATH_C_MODEL));
            return match mode.as_str() {
                "shadow" => dev_capture::run_path_c_shadow_benchmark(
                    &config,
                    &models_dir,
                    &model_path,
                    opts.bench_path_c_frames,
                    opts.path_c_threads,
                ),
                "closed-loop" => dev_capture::run_path_c_closed_loop_benchmark(
                    &config,
                    &models_dir,
                    &model_path,
                    opts.bench_path_c_frames,
                    opts.path_c_threads,
                ),
                other => {
                    eprintln!(
                        "Invalid --dev-bench-path-c mode '{other}'; expected 'shadow' or 'closed-loop'."
                    );
                    ExitCode::from(1)
                }
            };
        }
    }

    let deps = RuntimeDeps::production(models_dir);
    let mut rt = match ControllerRuntime::start(config_path.clone(), config.clone(), deps) {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("Fatal startup error: {err}");
            return ExitCode::from(1);
        }
    };

    if !opts.headless {
        let bridge = rt.bridge().clone();
        let gui_result = airbornesis_ui::run_dashboard(config_path, config, bridge);
        rt.shutdown();
        if let Err(err) = gui_result {
            eprintln!("Dashboard error: {err}");
            return ExitCode::from(1);
        }
        return ExitCode::SUCCESS;
    }

    let stop_signal = Arc::new(AtomicBool::new(false));
    let stop_flag_clone = Arc::clone(&stop_signal);
    if let Err(err) = ctrlc::set_handler(move || {
        stop_flag_clone.store(true, Ordering::Release);
    }) {
        eprintln!("Warning: failed to install Ctrl+C handler: {err}");
    }

    println!("Airbornesis headless mode active (Ctrl+C to exit safely).");
    println!("Config: {}", config_path.display());

    let mut last_status = None;
    while !stop_signal.load(Ordering::Acquire) {
        let snap = rt.bridge().snapshot();
        if last_status != Some(snap.status) {
            println!("[status] {:?}: {}", snap.status, snap.status_detail);
            last_status = Some(snap.status);
            if snap.status == RuntimeStatus::Stopped {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    println!("Shutting down cleanly and releasing all virtual inputs...");
    rt.shutdown();
    ExitCode::SUCCESS
}

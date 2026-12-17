#![forbid(unsafe_code)]
#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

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
}

fn parse_cli() -> CliOptions {
    let mut opts = CliOptions {
        headless: false,
        doctor: false,
        config_path: None,
        models_dir: None,
        show_help: false,
    };
    let mut args = std::env::args().skip(1);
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

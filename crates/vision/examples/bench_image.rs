#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use airbornesis_core::AppConfig;
use airbornesis_vision::VisionPipeline;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(image_path) = args.next() else {
        eprintln!(
            "Usage: cargo run -p airbornesis-vision --example bench_image -- <image_path> [models_dir]"
        );
        return ExitCode::from(2);
    };
    let models_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets/models"));

    let img = match image::open(&image_path) {
        Ok(img) => img.to_rgb8(),
        Err(err) => {
            eprintln!("Failed to open image '{image_path}': {err}");
            return ExitCode::from(1);
        }
    };

    let (width, height) = img.dimensions();
    let rgb = img.into_raw();
    let config = AppConfig::default();

    let mut pipeline = match VisionPipeline::load_from_dir(&models_dir, &config) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Could not initialize vision pipeline: {err}");
            return ExitCode::from(1);
        }
    };

    println!(
        "Loaded ONNX sessions using provider: {}",
        pipeline.active_provider_name()
    );

    // Warm up and benchmark 10 iterations.
    let mut last_output = None;
    for iter in 0..11 {
        match pipeline.process_rgb24(&rgb, width, height, &config) {
            Ok(out) => {
                if iter > 0 {
                    println!(
                        "iter={iter:2} mode={:?} palm={:.2}ms lm={:.2}ms total={:.2}ms hand={}",
                        out.timings.mode,
                        out.timings.palm_ms,
                        out.timings.landmark_ms,
                        out.timings.total_ms,
                        out.landmarks.is_some(),
                    );
                }
                last_output = Some(out);
            }
            Err(err) => {
                eprintln!("Inference error on iteration {iter}: {err}");
                return ExitCode::from(1);
            }
        }
    }

    if let Some(out) = last_output {
        if let Some(lm) = out.landmarks {
            println!(
                "Detected {} hand (conf={:.3}):",
                if lm.is_right_hand { "Right" } else { "Left" },
                lm.confidence
            );
            for (idx, pt) in lm.points.iter().enumerate() {
                println!("  L{idx:02}: ({:.4}, {:.4}, {:.4})", pt.x, pt.y, pt.z);
            }
        } else {
            println!("No hand detected in '{image_path}'.");
        }
    }

    ExitCode::SUCCESS
}

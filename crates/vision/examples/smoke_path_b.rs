#![forbid(unsafe_code)]

//! Parity check & CPU latency benchmark for Path B FP32 and INT8 ONNX models
//! loaded directly from `../airbornesis-ml/storage/checkpoints/`.
//!
//! Run with:
//! `cargo run --release -p airbornesis-vision --features dev-capture --example smoke_path_b`

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use airbornesis_vision::{
    ACTION_INPUT_SIZE, ACTION_TENSOR_LEN, PATH_B_CLASS_NAMES, PATH_B_NUM_CLASSES,
    PathBActionSession, create_ort_env,
};

const MAX_ABS_TOL: f32 = 1e-4;
const WARMUP_RUNS: usize = 20;
const TIMED_RUNS: usize = 200;

struct ParityItem {
    rel_path: String,
    fp32_logits: [f32; PATH_B_NUM_CLASSES],
    fp32_top1: usize,
    int8_logits: [f32; PATH_B_NUM_CLASSES],
    int8_top1: usize,
}

fn main() -> ExitCode {
    let mut ml_dir = PathBuf::from("../airbornesis-ml");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--ml-dir"
            && let Some(p) = args.next()
        {
            ml_dir = PathBuf::from(p);
        }
    }

    let ckpt_dir = ml_dir.join("storage").join("checkpoints");
    let parity_path = ckpt_dir.join("path_b_rust_parity.json");
    let fp32_path = ckpt_dir.join("path_b_fp32.onnx");
    let int8_path = ckpt_dir.join("path_b_int8.onnx");

    let json_text = match fs::read_to_string(&parity_path) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("Failed to read {}: {err}", parity_path.display());
            return ExitCode::from(1);
        }
    };
    let items = match parse_parity_items(&json_text) {
        Ok(v) if !v.is_empty() => v,
        Ok(_) => {
            eprintln!("No items found in {}", parity_path.display());
            return ExitCode::from(1);
        }
        Err(err) => {
            eprintln!("Failed to parse {}: {err}", parity_path.display());
            return ExitCode::from(1);
        }
    };

    let env = match create_ort_env("smoke_path_b") {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Failed to init ORT environment: {err}");
            return ExitCode::from(1);
        }
    };

    println!(
        "Loaded {} parity items from {}",
        items.len(),
        parity_path.display()
    );

    if let Err(err) = check_model_parity(&env, "FP32", &fp32_path, &ml_dir, &items, false) {
        eprintln!("FP32 parity FAILED: {err}");
        return ExitCode::from(1);
    }
    if let Err(err) = check_model_parity(&env, "INT8", &int8_path, &ml_dir, &items, true) {
        eprintln!("INT8 parity FAILED: {err}");
        return ExitCode::from(1);
    }

    println!(
        "\n=== Rust ort CPUExecutionProvider Latency (warmup={WARMUP_RUNS}, runs={TIMED_RUNS}) ==="
    );
    println!(
        "{:<8} {:>8} {:>10} {:>10} {:>10}",
        "Model", "Threads", "Mean (ms)", "P50 (ms)", "P95 (ms)"
    );
    println!("{}", "-".repeat(52));
    for (label, path) in [("FP32", &fp32_path), ("INT8", &int8_path)] {
        for threads in [1usize, 2, 4] {
            match bench_model(&env, path, threads) {
                Ok((mean_ms, p50_ms, p95_ms)) => {
                    println!(
                        "{label:<8} {threads:>8} {mean_ms:>10.2} {p50_ms:>10.2} {p95_ms:>10.2}"
                    );
                }
                Err(err) => {
                    eprintln!("Benchmark failed for {label} t={threads}: {err}");
                    return ExitCode::from(1);
                }
            }
        }
    }

    println!("\n[smoke_path_b] PASS");
    ExitCode::SUCCESS
}

fn check_model_parity(
    env: &ort::environment::Environment,
    label: &str,
    model_path: &Path,
    ml_dir: &Path,
    items: &[ParityItem],
    is_int8: bool,
) -> Result<(), String> {
    let mut sess = PathBActionSession::load(env, model_path, 1)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;

    let mut max_diff = 0.0_f32;
    let mut sum_diff = 0.0_f64;
    let mut total_vals = 0usize;
    let mut agreements = 0usize;
    let mut worst_path = String::new();

    for item in items {
        let img_path = ml_dir.join(&item.rel_path);
        let tensor = load_png_as_nchw_f32(&img_path)?;
        let actual = sess
            .run_nchw(&tensor)
            .map_err(|e| format!("infer {}: {e}", item.rel_path))?;

        let (expected, expected_top1) = if is_int8 {
            (&item.int8_logits, item.int8_top1)
        } else {
            (&item.fp32_logits, item.fp32_top1)
        };

        let mut actual_top1 = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        for i in 0..PATH_B_NUM_CLASSES {
            let d = (actual[i] - expected[i]).abs();
            sum_diff += f64::from(d);
            total_vals += 1;
            if d > max_diff {
                max_diff = d;
                worst_path.clone_from(&item.rel_path);
            }
            if actual[i] > best_logit {
                best_logit = actual[i];
                actual_top1 = i;
            }
        }
        if actual_top1 == expected_top1 {
            agreements += 1;
        } else {
            eprintln!(
                "  [MISMATCH {label}] {}: rust={} ({}) py={} ({})",
                item.rel_path,
                actual_top1,
                PATH_B_CLASS_NAMES[actual_top1],
                expected_top1,
                PATH_B_CLASS_NAMES[expected_top1]
            );
        }
    }

    let mean_diff = sum_diff / total_vals.max(1) as f64;
    let agree_pct = (agreements as f64 / items.len().max(1) as f64) * 100.0;
    println!(
        "[{label} parity] n={} max_abs_diff={max_diff:.6e} mean_abs_diff={mean_diff:.6e} \
         top1_agreement={agree_pct:.2}% (worst={worst_path})",
        items.len()
    );

    if max_diff >= MAX_ABS_TOL {
        return Err(format!("max_abs_diff {max_diff:.6e} >= {MAX_ABS_TOL:.1e}"));
    }
    if agreements != items.len() {
        return Err(format!("top1 agreement {agreements}/{}", items.len()));
    }
    Ok(())
}

fn bench_model(
    env: &ort::environment::Environment,
    model_path: &Path,
    threads: usize,
) -> Result<(f64, f64, f64), String> {
    let mut sess = PathBActionSession::load(env, model_path, threads)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let mut dummy = vec![0.0_f32; ACTION_TENSOR_LEN];
    for (i, v) in dummy.iter_mut().enumerate() {
        *v = ((i % 256) as f32) * (1.0 / 255.0);
    }

    for _ in 0..WARMUP_RUNS {
        let _ = sess.run_nchw(&dummy).map_err(|e| e.to_string())?;
    }

    let mut samples_ms = Vec::with_capacity(TIMED_RUNS);
    for _ in 0..TIMED_RUNS {
        let t0 = Instant::now();
        let _ = sess.run_nchw(&dummy).map_err(|e| e.to_string())?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let mean = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
    let p50 = percentile_sorted(&samples_ms, 0.50);
    let p95 = percentile_sorted(&samples_ms, 0.95);
    Ok((mean, p50, p95))
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn load_png_as_nchw_f32(path: &Path) -> Result<Vec<f32>, String> {
    let img = image::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if w as usize != ACTION_INPUT_SIZE || h as usize != ACTION_INPUT_SIZE {
        return Err(format!(
            "expected {ACTION_INPUT_SIZE}x{ACTION_INPUT_SIZE} crop in {}, got {w}x{h}",
            path.display()
        ));
    }
    let raw = img.into_raw();
    let plane = ACTION_INPUT_SIZE * ACTION_INPUT_SIZE;
    let mut out = vec![0.0_f32; ACTION_TENSOR_LEN];
    let inv_255 = 1.0_f32 / 255.0;
    for px in 0..plane {
        out[px] = raw[px * 3] as f32 * inv_255;
        out[plane + px] = raw[px * 3 + 1] as f32 * inv_255;
        out[2 * plane + px] = raw[px * 3 + 2] as f32 * inv_255;
    }
    Ok(out)
}

fn parse_parity_items(text: &str) -> Result<Vec<ParityItem>, String> {
    let items_key = text
        .find("\"items\"")
        .ok_or_else(|| "missing \"items\" field".to_string())?;
    let arr_start = text[items_key..]
        .find('[')
        .map(|o| items_key + o + 1)
        .ok_or_else(|| "missing items array".to_string())?;

    let mut items = Vec::new();
    let mut pos = arr_start;
    while let Some(obj_open_rel) = text[pos..].find('{') {
        let obj_open = pos + obj_open_rel;
        if text[pos..obj_open].contains(']') {
            break;
        }
        let obj_close = text[obj_open..]
            .find('}')
            .map(|o| obj_open + o)
            .ok_or_else(|| "unterminated item object".to_string())?;
        let obj = &text[obj_open + 1..obj_close];

        let rel_path = extract_json_string(obj, "rel_path")?;
        let fp32_logits = extract_f32_array_10(obj, "fp32_logits")?;
        let fp32_top1 = extract_usize(obj, "fp32_top1")?;
        let int8_logits = extract_f32_array_10(obj, "int8_logits")?;
        let int8_top1 = extract_usize(obj, "int8_top1")?;

        items.push(ParityItem {
            rel_path,
            fp32_logits,
            fp32_top1,
            int8_logits,
            int8_top1,
        });
        pos = obj_close + 1;
    }
    Ok(items)
}

fn extract_json_string(obj: &str, key: &str) -> Result<String, String> {
    let needle = format!("\"{key}\"");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing key {key}"))?;
    let after_colon = obj[k + needle.len()..]
        .find(':')
        .map(|o| k + needle.len() + o + 1)
        .ok_or_else(|| format!("missing ':' for {key}"))?;
    let quote_start = obj[after_colon..]
        .find('"')
        .map(|o| after_colon + o + 1)
        .ok_or_else(|| format!("missing opening quote for {key}"))?;
    let quote_end = obj[quote_start..]
        .find('"')
        .map(|o| quote_start + o)
        .ok_or_else(|| format!("missing closing quote for {key}"))?;
    Ok(obj[quote_start..quote_end].to_string())
}

fn extract_usize(obj: &str, key: &str) -> Result<usize, String> {
    let needle = format!("\"{key}\"");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing key {key}"))?;
    let after_colon = obj[k + needle.len()..]
        .find(':')
        .map(|o| k + needle.len() + o + 1)
        .ok_or_else(|| format!("missing ':' for {key}"))?;
    let rest = obj[after_colon..].trim_start();
    let len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if len == 0 {
        return Err(format!("missing integer for {key}"));
    }
    rest[..len]
        .parse::<usize>()
        .map_err(|e| format!("bad int for {key}: {e}"))
}

fn extract_f32_array_10(obj: &str, key: &str) -> Result<[f32; PATH_B_NUM_CLASSES], String> {
    let needle = format!("\"{key}\"");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing key {key}"))?;
    let start = obj[k + needle.len()..]
        .find('[')
        .map(|o| k + needle.len() + o + 1)
        .ok_or_else(|| format!("missing '[' for {key}"))?;
    let end = obj[start..]
        .find(']')
        .map(|o| start + o)
        .ok_or_else(|| format!("missing ']' for {key}"))?;
    let mut out = [0.0_f32; PATH_B_NUM_CLASSES];
    let parts: Vec<&str> = obj[start..end].split(',').collect();
    if parts.len() != PATH_B_NUM_CLASSES {
        return Err(format!(
            "expected {PATH_B_NUM_CLASSES} floats for {key}, got {}",
            parts.len()
        ));
    }
    for (i, part) in parts.iter().enumerate() {
        out[i] = part
            .trim()
            .parse::<f32>()
            .map_err(|e| format!("bad float at {key}[{i}]: {e}"))?;
    }
    Ok(out)
}

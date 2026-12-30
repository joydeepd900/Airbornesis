#![forbid(unsafe_code)]

//! Offline parity check & CPU latency benchmark for Path C (`Airbornesis-HandNet`)
//! FP32 and INT8 ONNX models side-by-side against MediaPipe Lite.
//!
//! Run with:
//! `cargo run --release -p airbornesis-vision --features dev-capture --example smoke_path_c`

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use airbornesis_core::ComputeConfig;
use airbornesis_vision::{
    ACTION_INPUT_SIZE, ACTION_TENSOR_LEN, HAND_NET_NUM_KEYPOINTS, HAND_NET_SIMCC_LEN,
    HAND_NET_SOFT_ARGMAX_RADIUS, HAND_NET_SOFT_ARGMAX_TAU, HandLandmarkEstimator, HandNetRawOutput,
    HandNetSession, HandRoi, PATH_B_NUM_CLASSES, SimccDecodeMode, create_ort_env, decode_simcc_2d,
};

const MAX_ABS_TOL: f32 = 1e-5;
const MAX_KP_PX_TOL: f32 = 1e-3;
const WARMUP_RUNS: usize = 20;
const TIMED_RUNS: usize = 200;

struct ExpectedOutputs {
    simcc_x: Vec<f32>,
    simcc_y: Vec<f32>,
    rel_z: [f32; HAND_NET_NUM_KEYPOINTS],
    presence: f32,
    handedness: f32,
    action_logits: [f32; PATH_B_NUM_CLASSES],
    kp2d_argmax: [(f32, f32); HAND_NET_NUM_KEYPOINTS],
    kp2d_soft: [(f32, f32); HAND_NET_NUM_KEYPOINTS],
}

struct ParityItem {
    rel_path: String,
    fp32: ExpectedOutputs,
    int8: ExpectedOutputs,
}

fn main() -> ExitCode {
    let mut ml_dir = PathBuf::from("../airbornesis-ml");
    let mut mp_path = PathBuf::from("assets/models/handpose_estimation_mediapipe_2023feb.onnx");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--ml-dir"
            && let Some(p) = args.next()
        {
            ml_dir = PathBuf::from(p);
        } else if arg == "--mediapipe-model"
            && let Some(p) = args.next()
        {
            mp_path = PathBuf::from(p);
        }
    }

    let ckpt_dir = ml_dir.join("storage").join("checkpoints");
    let parity_path = ckpt_dir.join("path_c_rust_parity.json");
    let fp32_path = ckpt_dir.join("hand_net_fp32.onnx");
    let int8_path = ckpt_dir.join("hand_net_int8.onnx");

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

    let env = match create_ort_env("smoke_path_c") {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Failed to init ORT environment: {err}");
            return ExitCode::from(1);
        }
    };

    println!(
        "Loaded {} Path C parity items from {}",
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
        "{:<16} {:>7} {:>10} {:>10} {:>10} {:>10}",
        "Model", "Threads", "Mean (ms)", "P50 (ms)", "P95 (ms)", "P99 (ms)"
    );
    println!("{}", "-".repeat(68));

    for (label, path) in [("HandNet FP32", &fp32_path), ("HandNet INT8", &int8_path)] {
        for threads in [1usize, 2, 4] {
            match bench_hand_net(&env, path, threads) {
                Ok((mean, p50, p95, p99)) => {
                    println!(
                        "{label:<16} {threads:>7} {mean:>10.2} {p50:>10.2} {p95:>10.2} {p99:>10.2}"
                    );
                }
                Err(err) => {
                    eprintln!("Benchmark failed for {label} t={threads}: {err}");
                    return ExitCode::from(1);
                }
            }
        }
    }

    if mp_path.is_file() {
        for threads in [1usize, 2, 4] {
            match bench_mediapipe(&env, &mp_path, threads) {
                Ok((mean, p50, p95, p99)) => {
                    println!(
                        "{:<16} {threads:>7} {mean:>10.2} {p50:>10.2} {p95:>10.2} {p99:>10.2}",
                        "MediaPipe Lite"
                    );
                }
                Err(err) => {
                    eprintln!("Benchmark failed for MediaPipe Lite t={threads}: {err}");
                    return ExitCode::from(1);
                }
            }
        }
    } else {
        println!(
            "(MediaPipe Lite model not found at {}; skipped comparison)",
            mp_path.display()
        );
    }

    println!("\n[smoke_path_c] PASS");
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
    let mut sess = HandNetSession::load(env, model_path, 1)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let mut raw = HandNetRawOutput::default();

    let mut max_sx = 0.0_f32;
    let mut max_sy = 0.0_f32;
    let mut max_z = 0.0_f32;
    let mut max_pres = 0.0_f32;
    let mut max_hand = 0.0_f32;
    let mut max_act = 0.0_f32;
    let mut max_kp_arg = 0.0_f32;
    let mut max_kp_soft = 0.0_f32;
    let mut act_agree = 0usize;

    let soft_mode = SimccDecodeMode::LocalSoftArgmax {
        radius: HAND_NET_SOFT_ARGMAX_RADIUS,
        tau: HAND_NET_SOFT_ARGMAX_TAU,
    };

    for item in items {
        let tensor = load_png_as_nchw_f32(&ml_dir.join(&item.rel_path))?;
        sess.run_nchw_raw(&tensor, &mut raw)
            .map_err(|e| format!("infer {}: {e}", item.rel_path))?;
        let exp = if is_int8 { &item.int8 } else { &item.fp32 };

        for i in 0..HAND_NET_SIMCC_LEN {
            max_sx = max_sx.max((raw.simcc_x[i] - exp.simcc_x[i]).abs());
            max_sy = max_sy.max((raw.simcc_y[i] - exp.simcc_y[i]).abs());
        }
        for i in 0..HAND_NET_NUM_KEYPOINTS {
            max_z = max_z.max((raw.rel_z[i] - exp.rel_z[i]).abs());
        }
        max_pres = max_pres.max((raw.presence_logit - exp.presence).abs());
        max_hand = max_hand.max((raw.handedness_logit - exp.handedness).abs());
        for i in 0..PATH_B_NUM_CLASSES {
            max_act = max_act.max((raw.action_logits[i] - exp.action_logits[i]).abs());
        }

        let got_arg = decode_simcc_2d(&raw.simcc_x, &raw.simcc_y, SimccDecodeMode::Argmax);
        let got_soft = decode_simcc_2d(&raw.simcc_x, &raw.simcc_y, soft_mode);
        for i in 0..HAND_NET_NUM_KEYPOINTS {
            max_kp_arg = max_kp_arg
                .max((got_arg[i].0 - exp.kp2d_argmax[i].0).abs())
                .max((got_arg[i].1 - exp.kp2d_argmax[i].1).abs());
            max_kp_soft = max_kp_soft
                .max((got_soft[i].0 - exp.kp2d_soft[i].0).abs())
                .max((got_soft[i].1 - exp.kp2d_soft[i].1).abs());
        }

        if argmax(&raw.action_logits) == argmax(&exp.action_logits) {
            act_agree += 1;
        }
    }

    println!(
        "[{label} parity] n={} sx={max_sx:.2e} sy={max_sy:.2e} z={max_z:.2e} \
         pres={max_pres:.2e} hand={max_hand:.2e} act={max_act:.2e} \
         kp_arg={max_kp_arg:.2e}px kp_soft={max_kp_soft:.2e}px act_top1={act_agree}/{}",
        items.len(),
        items.len()
    );

    let worst = [max_sx, max_sy, max_z, max_pres, max_hand, max_act]
        .into_iter()
        .fold(0.0_f32, f32::max);
    if worst >= MAX_ABS_TOL {
        return Err(format!("max_abs_diff {worst:.6e} >= {MAX_ABS_TOL:.1e}"));
    }
    if max_kp_arg > 0.0 || max_kp_soft > MAX_KP_PX_TOL {
        return Err(format!(
            "keypoint decode mismatch: arg={max_kp_arg:.4e}px soft={max_kp_soft:.4e}px"
        ));
    }
    if act_agree != items.len() {
        return Err(format!("action top1 mismatch: {act_agree}/{}", items.len()));
    }
    Ok(())
}

fn argmax(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn bench_hand_net(
    env: &ort::environment::Environment,
    model_path: &Path,
    threads: usize,
) -> Result<(f64, f64, f64, f64), String> {
    let mut sess = HandNetSession::load(env, model_path, threads)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let mut raw = HandNetRawOutput::default();
    let mut dummy = vec![0.0_f32; ACTION_TENSOR_LEN];
    for (i, v) in dummy.iter_mut().enumerate() {
        *v = ((i % 256) as f32) * (1.0 / 255.0);
    }
    for _ in 0..WARMUP_RUNS {
        sess.run_nchw_raw(&dummy, &mut raw)
            .map_err(|e| e.to_string())?;
    }
    let mut ms = Vec::with_capacity(TIMED_RUNS);
    for _ in 0..TIMED_RUNS {
        let t0 = Instant::now();
        sess.run_nchw_raw(&dummy, &mut raw)
            .map_err(|e| e.to_string())?;
        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(stats_ms(&mut ms))
}

fn bench_mediapipe(
    env: &ort::environment::Environment,
    model_path: &Path,
    threads: usize,
) -> Result<(f64, f64, f64, f64), String> {
    let cfg = ComputeConfig {
        intra_threads: threads,
        ..ComputeConfig::default()
    };
    let mut mp = HandLandmarkEstimator::load(env, model_path, &cfg)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let w = 640u32;
    let h = 480u32;
    let rgb = vec![128u8; (w * h * 3) as usize];
    let roi = HandRoi {
        center_x: 320.0,
        center_y: 240.0,
        size: 240.0,
        angle_rad: 0.0,
    };
    for _ in 0..WARMUP_RUNS {
        let _ = mp
            .estimate_unmirrored(&rgb, w, h, &roi)
            .map_err(|e| e.to_string())?;
    }
    let mut ms = Vec::with_capacity(TIMED_RUNS);
    for _ in 0..TIMED_RUNS {
        let t0 = Instant::now();
        let _ = mp
            .estimate_unmirrored(&rgb, w, h, &roi)
            .map_err(|e| e.to_string())?;
        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(stats_ms(&mut ms))
}

fn stats_ms(sorted: &mut [f64]) -> (f64, f64, f64, f64) {
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    let q = |p: f64| {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    (mean, q(0.50), q(0.95), q(0.99))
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

fn find_matching_brace(s: &str, open_idx: usize) -> Result<usize, String> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(open_idx) {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
    }
    Err("unterminated '{'".to_string())
}

fn find_matching_bracket(s: &str, open_idx: usize) -> Result<usize, String> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate().skip(open_idx) {
        if b == b'[' {
            depth += 1;
        } else if b == b']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Ok(i);
            }
        }
    }
    Err("unterminated '['".to_string())
}

fn parse_parity_items(text: &str) -> Result<Vec<ParityItem>, String> {
    let key = text
        .find("\"items\"")
        .ok_or_else(|| "missing \"items\"".to_string())?;
    let arr_open = text[key..]
        .find('[')
        .map(|o| key + o)
        .ok_or_else(|| "missing items '['".to_string())?;
    let arr_close = find_matching_bracket(text, arr_open)?;
    let arr = &text[arr_open + 1..arr_close];

    let mut items = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = arr[pos..].find('{') {
        let obj_open = pos + rel;
        let obj_close = find_matching_brace(arr, obj_open)?;
        let obj = &arr[obj_open + 1..obj_close];

        let rel_path = parse_string_field(obj, "rel_path")?;
        let fp32 = parse_expected_block(obj, "fp32")?;
        let int8 = parse_expected_block(obj, "int8")?;
        items.push(ParityItem {
            rel_path,
            fp32,
            int8,
        });
        pos = obj_close + 1;
    }
    Ok(items)
}

fn parse_expected_block(obj: &str, key: &str) -> Result<ExpectedOutputs, String> {
    let needle = format!("\"{key}\":");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing block {key}"))?;
    let open = obj[k + needle.len()..]
        .find('{')
        .map(|o| k + needle.len() + o)
        .ok_or_else(|| format!("missing '{{' for {key}"))?;
    let close = find_matching_brace(obj, open)?;
    let sub = &obj[open + 1..close];

    let simcc_x = parse_f32_vec(sub, "simcc_x", HAND_NET_SIMCC_LEN)?;
    let simcc_y = parse_f32_vec(sub, "simcc_y", HAND_NET_SIMCC_LEN)?;
    let rz_vec = parse_f32_vec(sub, "rel_z", HAND_NET_NUM_KEYPOINTS)?;
    let act_vec = parse_f32_vec(sub, "action_logits", PATH_B_NUM_CLASSES)?;
    let presence = parse_f32_scalar(sub, "presence")?;
    let handedness = parse_f32_scalar(sub, "handedness")?;
    let kp2d_argmax = parse_kp_pairs(sub, "kp2d_argmax")?;
    let kp2d_soft = parse_kp_pairs(sub, "kp2d_soft")?;

    let mut rel_z = [0.0_f32; HAND_NET_NUM_KEYPOINTS];
    rel_z.copy_from_slice(&rz_vec);
    let mut action_logits = [0.0_f32; PATH_B_NUM_CLASSES];
    action_logits.copy_from_slice(&act_vec);

    Ok(ExpectedOutputs {
        simcc_x,
        simcc_y,
        rel_z,
        presence,
        handedness,
        action_logits,
        kp2d_argmax,
        kp2d_soft,
    })
}

fn parse_string_field(obj: &str, key: &str) -> Result<String, String> {
    let needle = format!("\"{key}\":\"");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing string {key}"))?;
    let start = k + needle.len();
    let end = obj[start..]
        .find('"')
        .map(|o| start + o)
        .ok_or_else(|| format!("unterminated string {key}"))?;
    Ok(obj[start..end].to_string())
}

fn parse_f32_scalar(obj: &str, key: &str) -> Result<f32, String> {
    let needle = format!("\"{key}\":");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing scalar {key}"))?;
    let rest = obj[k + needle.len()..].trim_start();
    let len = rest
        .bytes()
        .take_while(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
        .count();
    rest[..len]
        .parse::<f32>()
        .map_err(|e| format!("bad scalar {key}: {e}"))
}

fn parse_f32_vec(obj: &str, key: &str, expected_len: usize) -> Result<Vec<f32>, String> {
    let needle = format!("\"{key}\":[");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing array {key}"))?;
    let start = k + needle.len();
    let end = obj[start..]
        .find(']')
        .map(|o| start + o)
        .ok_or_else(|| format!("unterminated array {key}"))?;
    let mut out = Vec::with_capacity(expected_len);
    for part in obj[start..end].split(',') {
        out.push(
            part.trim()
                .parse::<f32>()
                .map_err(|e| format!("bad float in {key}: {e}"))?,
        );
    }
    if out.len() != expected_len {
        return Err(format!(
            "array {key}: expected {expected_len}, got {}",
            out.len()
        ));
    }
    Ok(out)
}

fn parse_kp_pairs(obj: &str, key: &str) -> Result<[(f32, f32); HAND_NET_NUM_KEYPOINTS], String> {
    let needle = format!("\"{key}\":");
    let k = obj
        .find(&needle)
        .ok_or_else(|| format!("missing kp array {key}"))?;
    let open = obj[k + needle.len()..]
        .find('[')
        .map(|o| k + needle.len() + o)
        .ok_or_else(|| format!("missing '[' for {key}"))?;
    let close = find_matching_bracket(obj, open)?;
    let inner = &obj[open + 1..close];
    let mut out = [(0.0_f32, 0.0_f32); HAND_NET_NUM_KEYPOINTS];
    let mut pos = 0usize;
    let mut idx = 0usize;
    while let Some(rel) = inner[pos..].find('[') {
        let s = pos + rel + 1;
        let e = inner[s..]
            .find(']')
            .map(|o| s + o)
            .ok_or_else(|| format!("unterminated pair in {key}"))?;
        let mut parts = inner[s..e].split(',');
        let x = parts
            .next()
            .ok_or_else(|| format!("missing x in {key}[{idx}]"))?
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("bad x in {key}[{idx}]: {err}"))?;
        let y = parts
            .next()
            .ok_or_else(|| format!("missing y in {key}[{idx}]"))?
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("bad y in {key}[{idx}]: {err}"))?;
        if idx >= HAND_NET_NUM_KEYPOINTS {
            return Err(format!("too many pairs in {key}"));
        }
        out[idx] = (x, y);
        idx += 1;
        pos = e + 1;
    }
    if idx != HAND_NET_NUM_KEYPOINTS {
        return Err(format!(
            "kp array {key}: expected {HAND_NET_NUM_KEYPOINTS}, got {idx}"
        ));
    }
    Ok(out)
}

# Third-Party Notices

Airbornesis is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).
When built from source or distributed as standalone binaries (with `--features embed-models`), it uses or incorporates the following third-party models and open-source components.

---

## Pretrained Machine Learning Models

| Asset | Upstream Source | License |
| :--- | :--- | :--- |
| `palm_detection_mediapipe_2023feb.onnx` | [OpenCV Zoo — MediaPipe Palm Detection](https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe) (originally Google MediaPipe) | Apache-2.0 |
| `handpose_estimation_mediapipe_2023feb.onnx` | [OpenCV Zoo — MediaPipe Hand Pose Estimation](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe) (originally Google MediaPipe) | Apache-2.0 |

Model download scripts and pinned SHA-256 verification checksums live in [`assets/models/`](assets/models/README.md).

> **Optional `Airbornesis-HandNet` (Beta) weights (`--features embed-handnet`):** Standard Apache-2.0 release binaries (`--features embed-models`) incorporate only the Apache-2.0 MediaPipe models above. The optional `hand_net_int8.onnx` weights (when embedded via `--features embed-handnet` or placed on disk) are **not** licensed under Apache-2.0 — they were trained via offline distillation using:
> - [**HaGRIDv2**](https://github.com/hukenovs/hagrid) — *"Public license with attribution and conditions reserved"* ([`en_us.pdf`](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)): a custom reworked `CC BY-SA 4.0`-style ShareAlike license (no non-commercial clause; requires attribution and ShareAlike on adapted material).
> - [**WiLoR**](https://github.com/rolpotamias/WiLoR) / `wilor-mini` — **`CC BY-NC-ND 4.0`** (non-commercial, no derivatives).
> - [**MANO**](https://mano.is.tue.mpg.de/license.html) (used by `WiLoR-mini` during offline pseudo-labeling) — Max-Planck **non-commercial scientific research license** (prohibits using the model to train neural networks for commercial use).
>
> Accordingly, `hand_net_int8.onnx` is intended strictly for **non-commercial testing/research** unless re-distilled with a commercially permissive teacher.

---

## Bundled Fonts (SIL Open Font License 1.1)

| Family | Files Embedded | Upstream Source | License |
| :--- | :--- | :--- | :--- |
| `Plus Jakarta Sans` | `PlusJakartaSans-Regular.ttf`, `PlusJakartaSans-SemiBold.ttf` | [`tokotype/PlusJakartaSans`](https://github.com/tokotype/PlusJakartaSans) | SIL OFL 1.1 ([`OFL-PlusJakartaSans.txt`](assets/fonts/OFL-PlusJakartaSans.txt)) |
| `JetBrains Mono` | `JetBrainsMono-Regular.ttf` | [`JetBrains/JetBrainsMono`](https://github.com/JetBrains/JetBrainsMono) | SIL OFL 1.1 ([`OFL-JetBrainsMono.txt`](assets/fonts/OFL-JetBrainsMono.txt)) |

---

## Direct Rust & Runtime Dependencies

| Component | Version (Locked) | License | Upstream Repository |
| :--- | :--- | :--- | :--- |
| `ort` / `ort-sys` | `2.0.0-rc.15` | `MIT OR Apache-2.0` | https://github.com/pykeio/ort |
| ONNX Runtime (linked by `ort-sys`) | Upstream prebuilt | `MIT` | https://github.com/microsoft/onnxruntime |
| `eframe` (and `egui`) | `0.38.1` | `MIT OR Apache-2.0` | https://github.com/emilk/egui |
| `nokhwa` | `0.10.11` | `Apache-2.0` | https://github.com/l1npengtul/nokhwa |
| `tray-icon` | `0.27.0` | `MIT OR Apache-2.0` | https://github.com/tauri-apps/tray-icon |
| `ksni` (Linux StatusNotifierItem) | `0.3.9` | `Unlicense` | https://github.com/iovxw/ksni |
| `evdev` (Linux `/dev/uinput`) | `0.13.2` | `Apache-2.0 OR MIT` | https://github.com/cmr/evdev |
| `windows` (Win32 `SendInput` / Registry) | `0.101.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `image` | `0.25.10` | `MIT OR Apache-2.0` | https://github.com/image-rs/image |
| `png` | `0.18.1` | `MIT OR Apache-2.0` | https://github.com/image-rs/image-png |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `toml` | `0.8.23` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `directories` | `6.0.0` | `MIT OR Apache-2.0` | https://github.com/soc/directories-rs |
| `ctrlc` | `3.5.4` | `MIT OR Apache-2.0` | https://github.com/Detegr/rust-ctrlc |

The complete transitive dependency graph and exact package checksums are recorded in [`Cargo.lock`](Cargo.lock).

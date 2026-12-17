# Contributing to Airbornesis

> **Zero-barrier local testing:** `cargo test --workspace` runs the full headless unit & FSM test suite (**136 tests on Linux, 137 on Windows**) with **no webcam, GUI display server, or ONNX model files required**.

Thank you for helping improve Airbornesis! Whether you are fixing a platform edge case, tuning gesture ergonomics, or packaging for another Linux distro or Windows manager, this guide covers the architecture and rules to keep PRs clean and fast to review.

---

## 1. Crate Map & Hard Architectural Invariants

Airbornesis enforces strict crate isolation so domain math and gesture logic remain 100% portable and headlessly testable:

| Crate | Responsibility | Hard Rules |
| :--- | :--- | :--- |
| [`crates/core`](crates/core) | Config (`AppConfig`), One Euro filters, ballistics, 21-landmark geometry, deterministic Gesture FSM | `#![forbid(unsafe_code)]`; zero OS/camera/`ort`/GUI deps; zero per-frame heap allocations |
| [`crates/vision`](crates/vision) | ONNX Runtime (`ort = "=2.0.0-rc.15"`) inference, SSD palm decoding, letterbox & ROI warping | `#![forbid(unsafe_code)]`; keep `HandRoi` at `2.0x` palm box; construct at most one `ort::Environment` per process |
| [`crates/platform`](crates/platform) | `nokhwa` camera mailbox, Win32 `SendInput`, Linux `evdev`/`/dev/uinput`, global hotkeys, Windows Touchpad sync | **Only crate allowed `unsafe`**; every `unsafe` block requires a `// SAFETY:` comment (`undocumented_unsafe_blocks = "deny"`) |
| [`crates/ui`](crates/ui) | `eframe`/`egui` Monochrome Floating Studio dashboard, Calibration Wizard, system tray (`ksni` on Linux) | `#![forbid(unsafe_code)]`; zero background GPU/CPU UI repainting when minimized to tray |
| [`crates/app`](crates/app) | Runtime thread orchestration, bounded camera recovery, `--doctor`, `--headless`, panic/exit `release_all()` hooks | `#![forbid(unsafe_code)]` |

**Hot-path safety rules:**
- **Zero `.unwrap()` or `.expect()`** inside runtime frame loops (`core`, `vision`, `platform`, `app` worker/camera loops). Use typed `thiserror` errors and graceful degradation.
- **Always drop stale camera frames** via the 1-slot `LatestFrameMailbox` — never buffer frames in an unbounded queue.
- **Always call `InputInjector::release_all()`** on hand loss, pause, disconnect, `Ctrl+C`, panic, or exit so virtual mouse buttons or modifier keys never get stuck down.

---

## 2. Local Development Setup

### Prerequisites
- **Rust `1.95.0+`** (Edition `2024`, with `rustfmt` and `clippy`).
- **Windows:** MSVC Build Tools + Windows SDK.
- **Linux (Debian/Ubuntu or Fedora):**
  ```bash
  # Debian / Ubuntu
  sudo apt-get update && sudo apt-get install -y \
    build-essential pkg-config clang libclang-dev libudev-dev libv4l-dev \
    libdbus-1-dev libgl-dev libegl-dev libwayland-dev libxkbcommon-dev \
    libxkbcommon-x11-dev libx11-dev libxcb1-dev

  # Fedora Workstation
  sudo dnf install -y gcc gcc-c++ pkgconf-pkg-config clang-devel libv4l-devel \
    systemd-devel dbus-devel mesa-libGL-devel mesa-libEGL-devel \
    wayland-devel libxkbcommon-devel libxkbcommon-x11-devel libX11-devel libxcb-devel
  ```

### Running Tests (No Hardware or Models Needed)
```bash
cargo test --workspace
```

### Optional: Downloading ONNX Models & Running `--doctor`
If you want to run the live app, test `--features embed-models`, or check your local hardware:
```bash
# Linux
bash assets/models/download_models.sh
cargo run -p airbornesis-app -- --doctor
```
```powershell
# Windows
powershell -ExecutionPolicy Bypass -File assets/models/download_models.ps1
cargo run -p airbornesis-app -- --doctor
```

---

## 3. Pre-PR Verification Checklist

Run the same checks enforced by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) before opening a pull request:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

If you downloaded the ONNX weights, also verify the standalone `embed-models` build:

```bash
cargo clippy -p airbornesis-vision -p airbornesis-app --features embed-models --all-targets -- -D warnings
cargo test -p airbornesis-vision -p airbornesis-app --features embed-models
```

---

## 4. Pull Request Guidelines

- Keep PRs focused on a single bug fix, platform compatibility improvement, or feature.
- Add synthetic unit or FSM tests (`crates/core/tests/gesture_fsm_tests.rs` for gestures; mock traits for runtime/platform/UI tests) so regressions are caught without physical hardware.
- Update [`README.md`](README.md) or [`Guide.md`](Guide.md) if your change affects CLI flags, shortcuts, or configuration fields.
- In your PR description, mention which OS and display server/DE you tested on (e.g., Windows 11, Fedora GNOME Wayland, KDE Plasma 6, X11).

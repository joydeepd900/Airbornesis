<div align="center">

<img src="assets/branding/readme_header.png" alt="Airbornesis" width="680" />

<p>
  <a href="https://github.com/joydeepd900/Airbornesis/releases/latest"><img src="https://img.shields.io/badge/release-v0.3.0-brightgreen?style=flat-square" alt="Latest Release v0.3.0" /></a>
  <img src="https://img.shields.io/badge/platform-Windows%2011%20%7C%20Linux%20(Wayland%20%7C%20X11)-555555?style=flat-square" alt="Platform Windows 11 and Linux Wayland X11" />
  <img src="https://img.shields.io/badge/rust-1.95%2B-B7410E?style=flat-square" alt="Rust 1.95+" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-lightgrey?style=flat-square" alt="License Apache-2.0" />
</p>

**Airbornesis** turns any standard RGB webcam into a 100% offline, ultra-lightweight **spatial touchpad** for Windows 11 and Linux (Wayland / X11)—written in Rust with MediaPipe ONNX hand tracking and native OS input injection.

[Quick Start](#quick-start) · [Latest Release](https://github.com/joydeepd900/Airbornesis/releases/latest) · [Gesture Controls](#gesture-controls) · [User Guide](Guide.md) · [Contributing](CONTRIBUTING.md) · [Build from Source](#build-from-source)

</div>

---

## Visual Preview

|                                    Live Tracking & 21-Landmark Overlay                                    |                                         Virtual Box Swipes & Volume Glider                                          |                                          Dashboard & Calibration Wizard                                           |
| :-------------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------------------: |
| <img src="assets/media/live_tracking.png" alt="Live Hand Tracking and 21-Landmark Overlay" width="290" /> | <img src="assets/media/virtual_box_glider.png" alt="Virtual Box Swipes and Continuous Volume Glider" width="290" /> | <img src="assets/media/calibration_dashboard.png" alt="Dashboard and First-Run Calibration Wizard" width="290" /> |

<p align="center">
  <img src="assets/media/guide_gestures_preview.gif" alt="Built-in Animated Gesture Guide (Move Cursor, Fist Clutch, Left Click, Left Drag)" width="840" /><br />
  <sub>Built-in animated <b>User Guide</b> — Move Cursor, Fist Clutch freeze, Left Click ripple, and Click-and-Hold Drag</sub>
</p>

---

## Highlights

- **100% Offline & Private:** Zero cloud calls, zero telemetry, and zero frames written to disk. Pausing shuts off the webcam immediately.
- **Touchpad Muscle Memory & Crowd Immunity:** Relative palm-anchored ballistics with One Euro smoothing (optional **Dwell Stabilization**), predictive lead, follower micro-deadzone (`0.0006`), anti-pinch-drift click lookback, **Double-Click Snap**, parallel `OneEuro` **Smooth Landmarks** & rigid-palm ROI tracking, toggleable **Absolute Box** mapping, foreground-weighted acquisition with `4s` spatial memory, and opt-in **Crowd Filter**.
- **Single-Handed Gestures:** Quick click (`< 240 ms` default), drag (`Tilt Pinch Assist` via 3D `world_points` & lateral DIP + optional ~`5.5 s` **Personal Click** calibration), right/middle click, dedicated zero-lead 2D smooth scrolling with sticky axis lock, kinetic inertia & open-palm/fist brake, continuous pinch zoom with **Zoom Speed** scaling, and 3-finger / 4-finger virtual box swipes.
- **Windows 11 Touchpad Sync:** Reads Windows Precision Touchpad settings (`Alt+Tab`, `Virtual Desktops`, `Overview`, `Media Tracks`, `Volume`) with an instant **Swap 3F ↔ 4F** toggle.
- **Safety First:** Automatic `ReleaseAll` failsafe on hand loss (`>= 3` frames), pause, camera disconnect (with bounded auto-reconnect backoff), global hotkey (`Ctrl+Shift+Alt+A`), `Ctrl+C`, or exit.
- **Native & Lightweight:** Built in Rust (`eframe`/`egui` Glow renderer + `ort` ONNX Runtime + Win32 `SendInput` / Linux `/dev/uinput`) with zero-GPU/CPU overhead when minimized to tray.
- **Optional `HandNet (Beta)` Backend:** `MediaPipe` remains the default. Standalone releases also embed `Airbornesis-HandNet` (`hand_net_int8.onnx`, ~2× faster live CPU tracking) — switch anytime under **Camera & Compute → Landmark Model** (see [`Guide.md`](Guide.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for provenance and license terms).

---

## Gesture Controls

Full details, threshold tuning, and troubleshooting live in [`Guide.md`](Guide.md) and the built-in animated **User Guide** tab.

<p align="center">
  <img src="assets/media/gesture_system.svg" alt="Airbornesis Single-Handed Gesture System" width="880" />
</p>

| Action                   | Gesture                                 | Behavior                                                                                                  |
| :----------------------- | :-------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| **Move Cursor**          | Open hand (`>= 2` fingers open)         | Smooth palm-anchored pointer movement (`0–1` open fingers freezes cursor)                                 |
| **Clutch / Reposition**  | Closed Fist (`~50 ms`)                  | Freezes pointer so you can recenter your arm cleanly                                                      |
| **Left Click / Drag**    | Thumb + Index pinch                     | Quick release (`< 240 ms` default) clicks with lookback + Double-Click Snap; hold drags                 |
| **Right / Middle Click** | Thumb + Middle / Thumb + Ring pinch     | Quick pinch emits click on release (`>= 450 ms` cancels safely)                                           |
| **2D Smooth Scroll**     | Index + Middle up (Ring & Pinky curled) | Dedicated zero-lead 2D scroll with sticky axis lock, inertia & Open-Palm/Fist brake                       |
| **Pinch Zoom**           | Thumb + Index + Middle V-spread         | Continuous spread scaling (**Zoom Speed `0.3–3.0x`**) with lazy `Ctrl + Wheel` latch                     |
| **3F / 4F Virtual Box**  | Pinky-Up (`3F`) or Index-Up (`4F`)      | `75 ms` fingertip box lock for `Alt+Tab`, Desktops, Media, Window Max/Min, or continuous **Volume** glide |

---

## Architecture

<p align="center">
  <img src="assets/media/architecture.svg" alt="Airbornesis Runtime and Crate Architecture" width="880" />
</p>

<details>
<summary>Gesture State Machine Flow (Mermaid)</summary>

```mermaid
stateDiagram-v2
    [*] --> NoHand
    NoHand --> Tracking: Hand acquired (>=0.50 conf)
    Tracking --> FistClutch: All 4 curled (50 ms)
    FistClutch --> Tracking: >=2 fingers uncurled (32 ms)
    Tracking --> LeftPinchPending: Dominant Thumb+Index pinch
    LeftPinchPending --> Tracking: Release < drag_hold_ms (Lookback rewind + Click)
    LeftPinchPending --> LeftDragging: Hold >= drag_hold_ms or move > 0.025
    LeftDragging --> Tracking: Pinch released
    Tracking --> RightMiddlePending: Thumb+Middle / Thumb+Ring (<450 ms)
    RightMiddlePending --> Tracking: Click on release or timeout
    Tracking --> ScrollActive: Index+Middle up (90 ms)
    ScrollActive --> Tracking: Pose released (inertia / Open-Palm brake)
    Tracking --> ZoomActive: Thumb+Index+Middle V-spread (85 ms)
    ZoomActive --> Tracking: V-spread closed (Ctrl+Wheel)
    Tracking --> SwipeArmed: Pinky-Up (3F) or Index-Up (4F) (75 ms)
    SwipeArmed --> Tracking: Square box edge (+/-0.085) or Volume glide release
    Tracking --> NoHand: Hand lost >=3 frames (release_all)
```

</details>

| Crate                                | Responsibility                                                                                                                                                |
| :----------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`crates/core`](crates/core)         | Config, One Euro / Dwell / Landmark filters, ballistics, Personal Click fit, 21-landmark 2D+3D geometry, and Gesture FSM (`#![forbid(unsafe_code)]`, zero OS deps) |
| [`crates/vision`](crates/vision)     | ONNX Runtime (`ort`) inference, SSD palm decoding, crowd-filtered palm selection, rigid-palm stabilized ROI warping & slot-swap recovery |
| [`crates/platform`](crates/platform) | `nokhwa` camera mailbox, Win32 `SendInput`, Linux `evdev`/`uinput`, global hotkeys, Windows Touchpad Registry sync                                            |
| [`crates/ui`](crates/ui)             | `eframe`/`egui` Monochrome Floating Studio 6-tab dashboard, uncropped 21-landmark live stage, 4-step calibration wizard, system tray                          |
| [`crates/app`](crates/app)           | Runtime threads, camera recovery, `--doctor` diagnostics, safety panic/exit `release_all()` hooks, CLI (`--doctor`, `--headless`, `--config`, `--models-dir`) |

---

## Quick Start

### Option A: Standalone Executable (Windows 11 / Linux x64)

1. Download the release binary for your OS from the **[Latest Release](https://github.com/joydeepd900/Airbornesis/releases/latest)** page (bundles the MediaPipe ONNX models—no repository clone or extra files required).
   - _(Windows SmartScreen note: the standalone `.exe` is currently unsigned, so Windows may show **"Windows protected your PC"** — click **More info → Run anyway**, verify its SHA-256 against `SHA256SUMS.txt`, or [build from source](#option-b-build-from-source).)_
2. Launch `Airbornesis.exe` (Windows) or `./Airbornesis` (Linux, after `chmod +x`) to open the dashboard and system tray.
3. Run the **Calibration Wizard** once to fit your comfortable hand range and test gestures in sandbox mode.

### Option B: Build from Source

**Prerequisites:** Rust **`1.95.0+`** (Edition `2024`), plus:

- **Windows:** MSVC Build Tools & Windows SDK.
- **Linux (Debian-Ubuntu / Fedora):** C/C++ toolchain & headers for `nokhwa` (V4L2), `libudev`, D-Bus (`ksni`), `clang`/`bindgen`, and `eframe` (Mesa GL/EGL, Wayland, X11, `xkbcommon`):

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

1. **Clone and download the Apache-2.0 ONNX models** _(required before building the standalone binary with embedded weights)_:
   ```powershell
   # Windows
   powershell -ExecutionPolicy Bypass -File assets/models/download_models.ps1
   ```
   ```bash
   # Linux
   bash assets/models/download_models.sh
   ```
2. **Run the workspace test suite** _(runs headlessly without webcam or model files)_:
   ```bash
   cargo test --workspace
   ```
3. **Run or build the standalone release binary** _(with models embedded)_:
   ```powershell
   # Windows
   cargo build --release -p airbornesis-app --features embed-models
   .\target\release\Airbornesis.exe
   ```
   ```bash
   # Linux (set CARGO_TARGET_DIR if sharing a dual-boot repo to isolate target artifacts)
   cargo build --release -p airbornesis-app --features embed-models
   ./target/release/Airbornesis
   ```
4. **Run Diagnostics (`--doctor`) & Linux Setup:**
   - Run `Airbornesis.exe --doctor` (Windows) or `./Airbornesis --doctor` (Linux) anytime to verify webcam FPS, ONNX model loading/warmup, DirectML availability, `/dev/uinput` permissions & `input` group membership, and Linux workspace shortcut alignment.
   - If virtual input creation reports permission denied on Linux, ensure the `uinput` kernel module is loaded (`sudo modprobe uinput`) and apply the `udev` rule shown inside the app's **System** tab or in [`Guide.md`](Guide.md#12-launch-airbornesis) _(note: `GROUP="input", MODE="0660"` allows processes in that user account to inject virtual pointer and keyboard events)_.
   - On **GNOME Shell**, install and enable AppIndicator support (`gnome-shell-extension-appindicator` -> `gnome-extensions enable appindicatorsupport@rgcjonas.gmail.com`) so the `ksni` StatusNotifierItem tray icon renders in the top bar.

---

## Contributing

Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the crate architecture, safety invariants, and headless test workflow (`cargo test --workspace` runs without a webcam or ONNX model weights).

---

## License & Acknowledgments

- Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`Cargo.toml`](Cargo.toml).
- Third-party notices and model/dependency attributions are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Uses the Apache-2.0 MediaPipe Palm Detection & Hand Landmark ONNX exports from [**OpenCV Zoo**](https://github.com/opencv/opencv_zoo).
- Embeds SIL Open Font License 1.1 typefaces: [**Plus Jakarta Sans**](https://github.com/tokotype/PlusJakartaSans) and [**JetBrains Mono**](https://github.com/JetBrains/JetBrainsMono).
- Built with [`ort`](https://github.com/pykeio/ort), [`eframe`/`egui`](https://github.com/emilk/egui), [`nokhwa`](https://github.com/l1npengtul/nokhwa), [`evdev`](https://github.com/cmr/evdev), and [`tray-icon`](https://github.com/tauri-apps/tray-icon).

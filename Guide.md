# Airbornesis User Guide

**Airbornesis** turns your standard RGB webcam into a 100% offline spatial touchpad with gesture controls for Windows 11 and Linux (Wayland / X11).

---

## 1. Prerequisites & First-Time Setup

### 1.1 Download the ONNX Hand Models
Airbornesis does not bundle model weights in Git. Run once from the repo root:

- **Windows (PowerShell):**
  ```powershell
  .\assets\models\download_models.ps1
  ```
- **Linux / macOS (Bash):**
  ```bash
  ./assets/models/download_models.sh
  ```

Both scripts verify SHA-256 hashes and place `palm_detection_mediapipe_2023feb.onnx` and `handpose_estimation_mediapipe_2023feb.onnx` into `assets/models/`.

### 1.2 Launch Airbornesis
- **Desktop GUI + System Tray Mode:**
  ```powershell
  # Windows
  .\target\release\Airbornesis.exe
  ```
  ```bash
  # Linux
  ./target/release/Airbornesis
  ```
- **Diagnostics Mode (`--doctor`):**
  ```bash
  Airbornesis --doctor
  ```
  Verifies `config.toml`, ONNX models + warmup inference, DirectML / execution providers, live webcam capture FPS, Linux `/dev/uinput` + `input` group membership, and Linux desktop workspace shortcuts.
- **Headless Terminal Mode (no GUI window, `Ctrl+C` exits safely):**
  ```bash
  Airbornesis --headless
  ```
- **Optional CLI Flags:**
  ```text
  Airbornesis [--doctor] [--headless] [--config <path>] [--models-dir <dir>]
  ```
- **Linux Only (`/dev/uinput` & GNOME Tray):** If virtual input creation fails on Linux, ensure the `uinput` module is loaded (`sudo modprobe uinput`) and apply the udev rule shown in the `System` tab (grants `input` group access to `/dev/uinput`). *(Note: granting `GROUP="input", MODE="0660"` allows any process under that user account to inject virtual keyboard and pointer events.)* On GNOME Shell, enable `gnome-shell-extension-appindicator` so the `ksni` tray icon renders in the top bar.

---

## 2. Hand Gestures & Controls Reference

Hold one open hand comfortably in view of your webcam (`~40–70 cm` away, good front lighting). By default, **Selfie Mirror** is enabled so moving your hand right moves the cursor right.

| Action | Hand Pose & Motion | How It Behaves |
| :--- | :--- | :--- |
| **Move Cursor** | **Open Palm / >= 2 Fingers Open** (relaxed extended fingers) | Moves the cursor using your palm anchor when at least 2 fingers are open (`0–1` fingers extended pauses cursor movement cleanly). Default mode is **Relative Touchpad** (ballistic acceleration + One Euro smoothing). Switchable to **Absolute Box** in settings/tray. |
| **Clutch / Freeze Cursor** | **Closed Fist** (curl all 4 fingers: Index, Middle, Ring, Pinky; hold ~`50 ms`) | Freezes the cursor in place so you can reposition your arm back to the center without moving the pointer (just like lifting a mouse off a pad). Open `>= 2` fingers (`~33 ms`) to resume. |
| **Left Click** | Quick **Thumb + Index** pinch, then release `< 240 ms` *(default `drag_hold_ms`)* | Rewinds tiny pinch-pull drift (`80 ms` lookback, capped at `24 px`) and clicks once right where you aimed. |
| **Left Drag (Click & Hold)** | **Thumb + Index** pinch held `>= 240 ms` *(configurable `100–700 ms`)* (or moved `> 0.025` while pinched) | Holds Left Mouse Button down as you move your hand. Open Thumb + Index to drop/release. |
| **Right Click** | **Thumb + Middle** pinch, release `< 450 ms` | Emits Right Mouse Click on release (holding `>= 450 ms` cancels safely without clicking). *(Toggleable under Gestures.)* |
| **Middle Click** | **Thumb + Ring** pinch, release `< 450 ms` | Emits Middle Mouse Click on release (holding `>= 450 ms` cancels safely without clicking). *(Toggleable under Gestures.)* |
| **2D Smooth Scroll** | **Two Fingers Up:** Extend **Index + Middle** together (not spread in V), curl **Ring + Pinky** (thumb relaxed, tucked, or out), hold `90 ms`, then glide | Freezes cursor during the `90 ms` entry hold, then scrolls vertically/horizontally with a dedicated zero-lead filter and sticky axis lock. Defaults: **Natural Direction** (hand UP scrolls content UP), **Axis Lock** (clean straight vertical/horizontal scrolling), and **Kinetic Inertia** coasting when you drop back smoothly. **Opening all four fingers into an Open Palm (or clenching a Fist) stops scroll inertia immediately.** |
| **Pinch Zoom (`Ctrl + Wheel`)** | **Three-Way V-Spread:** Extend **Thumb + Index + Middle** spread apart (`Index–Middle` apart, Ring + Pinky curled), hold `85 ms` | Spreading **Thumb <-> Index** wider zooms in; bringing them closer zooms out smoothly via continuous spread accumulation and a latched `Ctrl` modifier (tune **Zoom Speed `0.3–3.0`** under Gestures). *(Toggleable under Gestures.)* |
| **3-Finger Pinky Swipe — Horiz (Virtual Box)** | Curl **Index + Middle + Ring** and raise **only Pinky** (thumb relaxed/curled won't click), pause `75 ms` until the **dashed fingertip box** locks around your **Pinky tip**, then push your Pinky past the **Left** or **Right** edge (`±0.11`) | Default **Alt-Tab Window Switch** (`550 ms` cooldown; emits `Alt+Tab` on Windows/KDE/XFCE/Cinnamon and `Alt+Escape` on GNOME so it cycles windows strictly within your current workspace). Also supports **Virtual Desktops** (**Left** → Next Desktop/Workspace; **Right** → Previous Desktop/Workspace — emits `Win+Ctrl+Right/Left` on Windows 11 and DE-appropriate workspace keys on Linux, e.g. `Ctrl+Alt+Right/Left` on GNOME/XFCE/Cinnamon/MATE/KDE) and **Media Tracks** (**Left** → Previous Track; **Right** → Next Track). Syncs with Windows 3-finger Touchpad presets (turn off **Touchpad Sync** under **Gestures** to pick manually). |
| **3-Finger Pinky Swipe — Vert (Virtual Box)** | Raise **only Pinky**, pause `75 ms` to lock the **dashed fingertip box** around your **Pinky tip**, then push past an edge (`±0.11`) or glide smoothly Up/Down (`Volume` mode) | Default **Overview**: **Up** = Task View (`Win + Tab` / `Super`), **Down** = Show Desktop (`Win + D` / `Super + D`). Optional **Window Max / Restore-Min** (**Up** = Maximize `Win+Up`, **Down** = Restore then Minimize on 2nd swipe `Win+Down`) and **Audio Volume** (axis-latched **continuous Up/Down glide** while Pinky stays raised — sideways drift won't trigger Media/Window switches once Volume engages). *(Stays inside `FistClutch` if you lift Pinky alone from a closed Fist — open >= 2 fingers first.)* |
| **4-Finger Index Swipe — Horiz (Virtual Box)** | Curl **Middle + Ring + Pinky** and raise **only Index** (thumb relaxed/curled won't click), pause `75 ms` until the **dashed fingertip box** locks around your **Index tip**, then push your Index past the **Left** or **Right** edge (`±0.11`) | Default **Virtual Desktops** (**Left** → Next Desktop; **Right** → Previous Desktop). Supports the same option set: **Virtual Desktops**, **Alt-Tab**, **Media Tracks**, or **Disabled**. Syncs with Windows 11 `FourFingerSlideEnabled` when **Touchpad Sync** is enabled. |
| **4-Finger Index Swipe — Vert (Virtual Box)** | Raise **only Index**, pause `75 ms` to lock the **dashed fingertip box** around your **Index tip**, then push past an edge (`±0.11`) or glide smoothly Up/Down (`Volume` mode) | Default **Overview** (Task View / Show Desktop). Supports **Overview**, **Window Max / Restore-Min**, **Audio Volume** (axis-latched continuous glide on `INDEX_TIP`), or **Disabled**. *(Stays inside `FistClutch` if lifting Index alone from a closed Fist — open >= 2 fingers first.)* |

### Safety Guarantees
- **Failsafe Hand-Loss Release:** Moving your hand out of frame for `>= 3` frames automatically releases any held mouse buttons or modifier keys (`ReleaseAll`).
- **Dominant Pinch Arbitration:** Only your tightest pinch triggers when fingers are close together, preventing accidental simultaneous Left + Right clicks.
- **Instant Scroll Brake:** Opening all fingers wide into an **Open Palm** (or clenching a Fist) stops kinetic scroll inertia immediately; relaxing softly out of scroll lets momentum coast smoothly.

---

## 3. Global Hotkey & System Tray Controls

- **Global Pause / Resume Hotkey (Windows):** Press **`Ctrl + Shift + Alt + A`** anywhere to toggle spatial control On/Off (automatically releases any pressed buttons when pausing). Configurable via `general.toggle_hotkey` in `config.toml`.
  - *(Linux Wayland note: global hotkeys are compositor-managed; bind your desktop shortcut to pause or use the system tray.)*
- **System Tray Icon:** Uses the **Airbornesis** logo (hover or right-click to check live **Active**, **Standby**, or **Paused** state).
- **Tray Menu Items:**
  - `Status: ...` (live status & FPS readout)
  - `Pause / Resume Control (Ctrl+Shift+Alt+A)`
  - `Mode: Relative Touchpad` / `Mode: Absolute Box`
  - `Open Dashboard...`
  - `Run Calibration Wizard...`
  - `Quit Airbornesis` (cleanly releases all virtual inputs and exits)

---

## 4. Dashboard Tabs & 4-Step Calibration Wizard

Once the dashboard window is open (`960x640`), the centered **Relative | Absolute** toggle and circular **Pause / Resume** control sit above the stage, while six navigation tabs (`Live`, `Pointer`, `Gestures`, `Camera`, `System`, `User Guide`) and the **Calibrate** wizard button live in the left docked sidebar:

1. **Live:** Full-bleed rounded camera + monochrome 21-landmark stage, translucent bottom-left status card (with `30 FPS` preview switch and last 4 gesture events), and vertically stacked **Pause / Resume Control** hero button above the **Performance** latency/sparkline card.
2. **Pointer:** Switch between **Relative Touchpad** and **Absolute Box** via the top capsule, tune **Sensitivity** (`0.2–3.0`), **Acceleration** (`0–1`), **Smoothness** (`0–1`), toggle **Dwell Stabilization** (optional stationary-hover damping, off by default so slow sweeps stay responsive), **Predictive Lead** (`0–25 ms`), **Micro-Deadzone** (`0.0006` default), **Click-Lookback** (`0–140 ms`), **Drag Hold** (`100–700 ms`, default `240 ms`), **Double-Click Snap** (`0–800 ms`, default `420 ms`), **Active Zone** bounds (`[Left, Top, Right, Bottom]`), and an optional corner PiP live preview toggle (`Show PiP` / `Hide PiP`).
3. **Gestures:** Organized into *Clicks & Scrolling* and *Zoom & Multi-Finger Swipes* cards: toggle Right Click and Middle Click; choose Pinch Sensitivity presets (**Tight `0.24`**, **Balanced `0.28`**, **Relaxed `0.32`**); toggle **Tilt Pinch Assist** and **Smooth Landmarks**; run the optional ~`5.5 s` **Personal Click** calibration (`Calibrate…` / `Clear`, safely sandboxed across Open, Tilted Left-Click, and Right-Click); configure 2D Scroll toggles (Enable, Natural Direction, Axis Lock, Kinetic Inertia, Scroll Speed `0.3–3.0`); toggle Pinch Zoom and tune **Zoom Speed** (`0.3–3.0`); toggle **3-Finger Swipes** and **4-Finger Swipes**; flip **Swap 3F ↔ 4F** pill switch to swap 3-finger vs 4-finger controls between Pinky-Up and Index-Up without altering saved preferences; toggle **Touchpad Sync** (reads `ThreeFingerSlideEnabled` & `FourFingerSlideEnabled` modes `0–3`), or turn off **Touchpad Sync** to customize 3-Finger and 4-Finger Horizontal/Vertical combos independently (`Alt-Tab`, `Virtual Desktops`, `Media Tracks`, `Disabled`; `Overview`, `Window Max / Restore-Min`, `Audio Volume`, `Disabled`), plus **Linux Workspace Keys** on Linux (`Auto`, `Super + PageUp / PageDown`, `Ctrl + Alt + Left / Right`, etc.).
4. **Camera:** Select webcam device + `Refresh`, switch `30` / `60 FPS`, toggle **Selfie Mirror** or **Crowd Filter** (lock to foreground hand size and ignore passersby behind your desk), set **Idle Power Saver FPS** (`3–15 FPS` when no hand is present), choose ONNX **Execution Provider** (**CPU**, **DirectML**, etc.), set intra-op threads, and toggle the optional corner PiP preview.
5. **System:** Full-width *Diagnostics & Latency* card with stage timings (`Capture`, `Palm`, `Landmark`, `Total`, `FPS`) and area sparkline, *Startup & Hotkeys* (`Start Minimized`, `Start Paused`, global hotkey), and *Environment & Config* (OS input backend / Linux `/dev/uinput` helper, `Copy Config Path`, `Reset All Settings`).
6. **User Guide:** Built-in interactive manual with 10 live animated monochrome gesture cards and a shortcuts/tray reference summary.

### 4-Step Calibration Wizard
1. **Step 1 — Hand Check:** Hold your dominant hand steady for 1 second until all 21 landmarks lock.
2. **Step 2 — Comfort Box:** Sweep your wrist around your comfortable range to fit `[active_zone]` (or keep the default 70% box `[0.15, 0.15, 0.85, 0.85]`).
3. **Step 3 — Gesture Sandbox:** Safely practice **Left Pinch**, **Fist Clutch**, and **2D Scroll** while OS clicks are suppressed, then finish or optionally run Step 4.
4. **Step 4 — Personal Left-Click Fit (Optional):** Record `1.5s Open Hover`, `2.0s Natural/Tilted Left-Clicks`, and `2.0s Right-Clicks` safely in Sandbox Mode; fits a local pure-Rust model (`< 80 ms`) and saves `personal_click.toml` beside `config.toml`.

---

## 5. Configuration File (`config.toml`)

Airbornesis saves settings atomically using `directories::ProjectDirs::from("", "", "Airbornesis")` (`config_dir().join("config.toml")`), or pass `--config <path>`:
- **Windows typical path:** `%APPDATA%\Airbornesis\config\config.toml`
- **Linux typical path:** `~/.config/airbornesis/config.toml`

Default layout (all fields optional — missing fields fill from defaults and out-of-range values clamp safely):

```toml
version = 1

[general]
start_paused = false
start_minimized = false
toggle_hotkey = "Ctrl+Shift+Alt+A"
show_mini_hud = false

[camera]
device_index = 0
preferred_width = 640
preferred_height = 480
preferred_fps = 60
mirror_horizontal = true
idle_search_fps = 6
idle_timeout_ms = 1500
crowd_filter = false

[compute]
provider = "cpu"                # "cpu" | "directml" | "cuda" | "openvino"
intra_threads = 2
landmark_backend = "mediapipe"  # "mediapipe" (default) | "hand_net" (optional beta)

[pointer]
mode = "relative"      # "relative" | "absolute"
sensitivity = 1.0
acceleration = 1.0
smoothness = 0.55
predictive_lead_ms = 15
deadzone = 0.0006
click_lookback_ms = 80
drag_hold_ms = 240
double_click_snap_ms = 420
dwell_damping = false
active_zone = [0.15, 0.15, 0.85, 0.85]

[gestures]
pinch_enter_ratio = 0.28
pinch_exit_ratio = 0.38
tilt_pinch_assist = true
smooth_landmarks = true
use_action_head_fusion = false  # opt-in left-pinch assist when landmark_backend = "hand_net"
enable_right_click = true
enable_middle_click = true
enable_scroll = true
scroll_speed = 1.0
scroll_natural = true
scroll_axis_lock = true
scroll_inertia = true
enable_zoom = true
zoom_speed = 1.0
enable_three_finger_swipe = true
enable_four_finger_swipe = true
swap_swipe_fingers = false
sync_touchpad_swipes = true
swipe_horizontal_action = "alt_tab"                    # "alt_tab" | "virtual_desktop" | "media_tracks" | "disabled"
swipe_vertical_action = "overview"                       # "overview" | "window_max_min" | "volume" | "disabled"
four_finger_swipe_horizontal_action = "virtual_desktop"  # "virtual_desktop" | "alt_tab" | "media_tracks" | "disabled"
four_finger_swipe_vertical_action = "overview"           # "overview" | "window_max_min" | "volume" | "disabled"
linux_workspace_shortcut = "auto"                        # "auto" | "super_page_up_down" | "ctrl_alt_arrows" | "super_ctrl_arrows" | "super_alt_arrows" | "ctrl_alt_up_down" | "super_ctrl_up_down" | "super_tab"
```

---

## 6. Troubleshooting Quick Tips

- **Quick system health check:** Run `Airbornesis --doctor` to verify config parsing, ONNX model warmup, DirectML/CPU execution providers, live webcam FPS, `/dev/uinput` + `input` group membership, and Linux workspace shortcuts.
- **Trying the `HandNet (Beta)` model:** Standalone releases embed both `MediaPipe` (default) and `HandNet (Beta)` — switch anytime under **Camera & Compute → Landmark Model**. Source builds without `embed-handnet` automatically download `hand_net_int8.onnx` via `assets/models/download_models.{sh,ps1}` (or place it in `<folder beside binary>/assets/models/`, `~/.local/share/airbornesis/models/` on Linux, `%LOCALAPPDATA%\Airbornesis\data\models\` on Windows, or pass `--models-dir <dir>`). Existing MediaPipe `personal_click.toml` profiles are automatically skipped while on `HandNet` and resume if you switch back to `MediaPipe`.
- **Left Click misses under slight hand tilt / double-clicks drift:** Keep **Tilt Pinch Assist** and **Smooth Landmarks** enabled under **Gestures** (`true` by default) and **Double-Click Snap** under **Pointer** (`420 ms` default). If your webcam blurs bent fingertips in dim backlighting, face a front light source and pinch the Thumb cleanly against either the tip or side pad of the Index finger while keeping Middle/Ring/Pinky upright.
- **People walking behind your desk (shared spaces):** Airbornesis already favors larger foreground palms on initial acquisition and remembers your last hand location briefly (`4s`) across short hand drops. If background people keep catching tracking when you raise your hand, turn on **Crowd Filter** under **Camera** (`crowd_filter = true`) so Stage-1 acquisition rejects smaller/distant background palms (`< 5.5%` frame height, raising up to `11%` after holding your hand for `500 ms`).
- **Webcam disconnected or busy:** Airbornesis releases all held inputs immediately, keeps transient decode glitches from dropping the stream, and retries camera connection automatically with bounded exponential backoff (`~15.5s` across 5 attempts). If the camera remains disconnected after retries exhaust, reconnect it (or choose another device in **Camera**) and click **Resume**.
- **Linux Virtual Desktops / Workspaces don't switch:** `Auto` picks `Ctrl+Alt+Left/Right` on GNOME, XFCE, Cinnamon, MATE, and KDE (and `Super+Ctrl+Up/Down` on COSMIC). If your desktop uses custom shortcuts (or KDE Plasma has KWin's workspace next/prev unbound), change **Linux Workspace Keys** under **Gestures** (or run `Airbornesis --doctor` to inspect your active GNOME binding).

- **Benchmarking with `bench_image` (`os error 3`):** Replace the placeholder `path\to\hand_photo.jpg` with an actual image file on disk, e.g.:
  ```powershell
  cargo run --release -p airbornesis-vision --example bench_image -- C:\Users\You\Pictures\hand.jpg
  ```
- **Cursor drifts too fast / shakes:** Increase `pointer.smoothness` (toward `0.75–0.85`), reduce `pointer.sensitivity` (e.g. `0.75`), or slightly raise `pointer.deadzone` (`0.0012`).
- **Accidental clicks while scrolling:** Hold **Index + Middle** clearly extended together (not spread in V) with **Ring + Pinky** curled; thumb position (tucked, relaxed, or out) is ignored once posed, and the `90 ms` entry hold freezes the cursor cleanly.
- **Pinky (3F) or Index (4F) Swipes don't arm / feel sluggish / Volume locked:** Raise **only Pinky** (3F, dashed fingertip box) or **only Index** (4F, dashed fingertip box) while curling the remaining fingers cleanly, pause `~75 ms` until the dashed Virtual Anchor Box locks around that fingertip (`PINKY SWIPE` / `INDEX SWIPE`), then push that fingertip out of any edge (or glide smoothly Up/Down in `PINKY VOL` / `INDEX VOL`). If dropdowns are disabled under **Gestures**, turn off **Touchpad Sync** to customize 3F/4F combos manually. Wrapping your thumb gently over the curled fingers will not trigger clicks, and lifting only Pinky or only Index while inside `FIST` clutch keeps `FistClutch` locked until >= 2 fingers open.
- **Emergency stop:** Hit `Ctrl+Shift+Alt+A` (or `Ctrl+C` in `--headless` mode) to release all inputs immediately.

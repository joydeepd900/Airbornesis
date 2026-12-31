# Airbornesis ONNX Models

Airbornesis uses the **Apache-2.0** licensed MediaPipe hand models from the **OpenCV Zoo**:

| Model | Stage | Input Tensor | Expected Size | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `palm_detection_mediapipe_2023feb.onnx` | Stage 1: Palm Detection | `[1, 192, 192, 3]` (`f32`, NHWC RGB `[0, 1]`) | 3,905,734 bytes (~3.72 MiB) | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` |
| `handpose_estimation_mediapipe_2023feb.onnx` | Stage 2 (default): 21-Landmark Hand Pose | `[1, 224, 224, 3]` (`f32`, NHWC RGB `[0, 1]`) | 4,099,621 bytes (~3.91 MiB) | `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c` |
| `hand_net_int8.onnx` | Stage 2 (optional, C7 MediaPipe-Full distilled): `Airbornesis-HandNet` INT8 multi-task | `[1, 3, 192, 192]` (`f32`, NCHW RGB `[0, 1]`) | 3,708,139 bytes (~3.54 MiB) | `04dda4a180fcce05ee8bc62b328686a62c97ededef3acb0113f20920a8392596` |

> **Optional `Airbornesis-HandNet` backend:** Hosted on Hugging Face ([`joydeepd900/airbornesis-handnet`](https://huggingface.co/joydeepd900/airbornesis-handnet), `CC BY-SA 4.0`-compatible ShareAlike terms; see [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)) and downloaded automatically by `download_models.{sh,ps1}`. Standalone releases embed both `MediaPipe` (default) and `HandNet (Beta)` via `--features "embed-models embed-handnet"`. Enable via `[compute] landmark_backend = "hand_net"` in `config.toml` or the Camera & Compute tab. Optional `[gestures] use_action_head_fusion = true` enables conservative left-pinch ActionHead assist.

> **Note:** OpenCV Zoo tracks `.onnx` weights via Git LFS. Do **not** download the raw GitHub blob page HTML or the 130-byte Git LFS pointer text file—use `media.githubusercontent.com` / `raw` with redirect following or the helper scripts below, which verify SHA-256 hashes automatically.

## Quick Download

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File assets/models/download_models.ps1
```

### Linux / macOS (Bash)
```bash
bash assets/models/download_models.sh
```

## Official Download URLs

### Primary (OpenCV Zoo GitHub LFS Media)
- `https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx`
- `https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx`

### Fallback Mirror (OpenCV Official Hugging Face Hub)
- `https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx`
- `https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx`

### `Airbornesis-HandNet` (Hugging Face Hub, Pinned Commit `6e96fd7`)
- `https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/6e96fd79d12db6763886a1396b264871a1c17bdb/hand_net_int8.onnx`
- `https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/main/hand_net_int8.onnx`

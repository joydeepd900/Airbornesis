#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "Error: neither sha256sum nor shasum found." >&2
    return 1
  fi

  if [[ "$actual" != "$expected" ]]; then
    echo "Checksum mismatch for $file:" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    return 1
  fi
}

download_and_verify() {
  local filename="$1"
  local primary_url="$2"
  local fallback_url="$3"
  local expected_sha256="$4"
  local dest="$SCRIPT_DIR/$filename"
  local tmp="$dest.tmp"

  if [[ -f "$dest" && -n "$expected_sha256" ]]; then
    if verify_sha256 "$dest" "$expected_sha256" 2>/dev/null; then
      echo "[ok] $filename already present and verified."
      return 0
    fi
  fi

  echo "[downloading] $filename ..."
  if ! curl -fL --retry 3 --connect-timeout 15 -o "$tmp" "$primary_url"; then
    echo "[fallback] primary failed; trying Hugging Face mirror..."
    curl -fL --retry 3 --connect-timeout 15 -o "$tmp" "$fallback_url"
  fi

  local size
  size="$(wc -c < "$tmp" | tr -d ' ')"
  if [[ "$size" -lt 102400 ]]; then
    echo "Error: downloaded $filename is unexpectedly small ($size bytes — possibly an LFS pointer)." >&2
    rm -f "$tmp"
    return 1
  fi

  if [[ -n "$expected_sha256" ]]; then
    if ! verify_sha256 "$tmp" "$expected_sha256"; then
      rm -f "$tmp"
      return 1
    fi
    echo "[verified] $filename (SHA-256 OK)"
  else
    echo "[saved] $filename ($size bytes; optional variant, no pinned hash)"
  fi

  mv -f "$tmp" "$dest"
}

download_and_verify \
  "palm_detection_mediapipe_2023feb.onnx" \
  "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
  "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx" \
  "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"

download_and_verify \
  "handpose_estimation_mediapipe_2023feb.onnx" \
  "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
  "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx" \
  "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

download_and_verify \
  "hand_net_int8.onnx" \
  "https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/6e96fd79d12db6763886a1396b264871a1c17bdb/hand_net_int8.onnx" \
  "https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/main/hand_net_int8.onnx" \
  "04dda4a180fcce05ee8bc62b328686a62c97ededef3acb0113f20920a8392596"

echo "All requested ONNX models are ready in $SCRIPT_DIR"

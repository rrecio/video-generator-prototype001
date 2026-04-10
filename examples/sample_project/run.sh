#!/usr/bin/env bash
# sample_launch_video — fast pillow slides + Piper TTS + subtitles + centered avatar
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
PIPER_MODEL="${HOME}/.local/share/piper-voices/en_US-lessac-medium.onnx"
OUT_DIR="artifacts/sample_launch_video"
AVATAR_FACE="${OUT_DIR}/avatar_face.png"

cd "$REPO_ROOT"

# Step 1: Generate AI presenter face (skipped if already exists)
if [ ! -f "$AVATAR_FACE" ]; then
  echo "==> Generating presenter face (one-time, ~30s)..."
  $PYTHON -m src.main generate-avatar-face "$SCRIPT_DIR/project_spec.json" \
    --out-dir "$OUT_DIR" \
    --diffusers-steps 40
fi

# Step 2: Full pipeline (pillow_slide is faster — no GPU needed for backgrounds)
echo "==> Running M4 pipeline..."
$PYTHON -m src.main run-m4-render "$SCRIPT_DIR/project_spec.json" \
  --out-dir "$OUT_DIR" \
  --image-backend pillow_slide \
  --tts-backend piper \
  --piper-model-path "$PIPER_MODEL" \
  --styled-subtitles \
  --avatar-backend sadtalker-auto \
  --avatar-image "$AVATAR_FACE" \
  --avatar-pip-position bottom-center \
  --avatar-pip-width 640 \
  --avatar-pip-height 640

echo ""
echo "Output: ${OUT_DIR}/render/sample_launch_video_draft_avatar.mp4"

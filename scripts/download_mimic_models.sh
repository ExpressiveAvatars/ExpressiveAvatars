#!/usr/bin/env bash
# Download MimicMotion + SVD weights for the RunPod /models volume.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/workers/mimicmotion/models}"
mkdir -p "$DEST/SVD"

# Prefer HF_TOKEN from the environment, then from repo .env (never print it).
if [[ -z "${HF_TOKEN:-}" && -f "$ROOT/.env" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ROOT/.env" | tail -1 | cut -d= -f2- | tr -d '"' | tr -d "'")"
  export HF_TOKEN
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "Using HF_TOKEN from environment/.env"
else
  echo "No HF_TOKEN set. For gated SVD:"
  echo "  1) Create a token: https://huggingface.co/settings/tokens"
  echo "  2) Accept license (same account): https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1"
  echo "  3) Put HF_TOKEN=... in .env"
fi

echo "Downloading MimicMotion_1-1.pth → $DEST"
huggingface-cli download tencent/MimicMotion MimicMotion_1-1.pth --local-dir "$DEST"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Not authenticated — skipping gated SVD download."
  exit 0
fi

echo "Downloading SVD XT 1.1 → $DEST/SVD/stable-video-diffusion-img2vid-xt-1-1"
echo "If this 403s, open the model page while logged in and click Agree / request access."
huggingface-cli download stabilityai/stable-video-diffusion-img2vid-xt-1-1 \
  --local-dir "$DEST/SVD/stable-video-diffusion-img2vid-xt-1-1"

echo "Done. Upload $DEST contents to your RunPod network volume at /models"
du -sh "$DEST" "$DEST"/SVD/* 2>/dev/null || true

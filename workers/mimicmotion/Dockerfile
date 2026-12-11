# RunPod Serverless worker for Tencent MimicMotion.
# Build (from repo root):
#   docker build --platform linux/amd64 -t YOUR_USER/mimicmotion-worker:v3 -f workers/mimicmotion/Dockerfile .
#   docker push YOUR_USER/mimicmotion-worker:v3
#
# Expects GPU with >=16GB VRAM. Mount weights at /models (see README).

FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    MIMIC_REPO_DIR=/opt/MimicMotion \
    MIMIC_CHECKPOINT_DIR=/models \
    MIMIC_WORK_DIR=/tmp/mimicmotion \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/MimicMotion

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git wget ca-certificates \
        libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt
RUN git clone --depth 1 https://github.com/tencent/MimicMotion.git ${MIMIC_REPO_DIR}

WORKDIR ${MIMIC_REPO_DIR}
COPY workers/mimicmotion/mimic-requirements.txt /tmp/mimic-requirements.txt
# Install Mimic deps, then force hub pin last so nothing upgrades past 0.25.x.
RUN pip install --no-cache-dir -U "pip<25" \
    && pip install --no-cache-dir -r /tmp/mimic-requirements.txt \
    && pip install --no-cache-dir --force-reinstall "huggingface_hub==0.25.2"

RUN mkdir -p ${MIMIC_CHECKPOINT_DIR} ${MIMIC_WORK_DIR}

# Weights live on the RunPod /models network volume (see scripts/download_mimic_models.sh).
# Do not COPY MimicMotion_1-1.pth or SVD into the image — too large for local builds.

COPY workers/mimicmotion/handler.py /handler.py
COPY workers/mimicmotion/requirements.txt /worker-requirements.txt
RUN pip install --no-cache-dir -r /worker-requirements.txt \
    && pip install --no-cache-dir --force-reinstall "huggingface_hub==0.25.2"

# Fail the image build if the known import regression is back.
RUN python - <<'PY'
from huggingface_hub import cached_download  # noqa: F401
import diffusers
from mimicmotion.utils.geglu_patch import patch_geglu_inplace
patch_geglu_inplace()
from mimicmotion.utils.loader import create_pipeline  # noqa: F401
print("smoke-ok", "diffusers", diffusers.__version__)
PY

CMD ["python", "-u", "/handler.py"]

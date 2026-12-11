# MimicMotion RunPod worker

Pose-guided plate renderer for Expressive Avatars. The local app plans an OpenPose/DWPose track, exports a colored pose MP4, and sends it here with a reference appearance image.

## Deploy

1. Download weights into a **network volume** mounted at `/models`:
   - `/models/MimicMotion_1-1.pth` from [tencent/MimicMotion](https://huggingface.co/tencent/MimicMotion)
   - Full SVD XT 1.1 tree (must include `model_index.json` and `unet/`):
     ```bash
     huggingface-cli download stabilityai/stable-video-diffusion-img2vid-xt-1-1 \
       --local-dir /models/SVD/stable-video-diffusion-img2vid-xt-1-1
     ```
   An empty `/models/SVD/...` folder is worse than none: Diffusers treats it as a local model and then cannot fall back to Hugging Face.
2. From the repo root:
   ```bash
   docker build --platform linux/amd64 \
     -t YOUR_DOCKERHUB_USER/mimicmotion-worker:v2 \
     -f workers/mimicmotion/Dockerfile .
   docker push YOUR_DOCKERHUB_USER/mimicmotion-worker:v2
   ```
   Use a new tag after dependency fixes. The Dockerfile runs an import smoke test
   (`cached_download` + MimicMotion loader) so a bad hub/diffusers combo fails at build time.
3. Point the Serverless endpoint at that image (GPU ≥16GB) and attach the `/models` volume.
4. Set in `.env`:
   ```
   RUNPOD_API_KEY=...
   RUNPOD_MIMIC_ENDPOINT_ID=...
   MIMIC_APPEARANCE_IMAGE=/path/to/avatar.png
   RENDERER=mimic
   ```

## Known failure modes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `cached_download` ImportError | hub ≥0.26 with diffusers 0.27 | Rebuild with pinned `huggingface_hub==0.25.2` (v2 image) |
| Missing checkpoint FileNotFoundError | No `/models` weights | Mount volume with MimicMotion + SVD |
| `not the path to a directory containing a config.json` | Empty/incomplete SVD folder, Hub unreachable | Download full SVD tree, or remove empty dir + allow HF network |
| Job queued, no workers | GPU capacity / max workers 0 | Active workers=1, add GPU fallbacks |
| `av` TypeError | av 13+ | Pinned `av==12.0.0` in this image |

## Input contract

| Field | Required | Notes |
| --- | --- | --- |
| `appearance_image` | yes | URL, data URI, or base64 |
| `pose_video` | preferred | DWPose-colored skeleton MP4 from `export_pose_video` |
| `motion_video` | optional | Person video if pose maps are not precomputed |
| `pose_precomputed` | default true when `pose_video` set | Skip DWPose detector |

## Smoke test without GPU

```bash
MIMIC_STUB_OUTPUT=/path/to/any.mp4 python -c "
from workers.mimicmotion.handler import handler
print(handler({'input': {'appearance_image': 'iVBORw0KGgo=', 'pose_video': 'AAAA'}}))
"
```

Use the Expressive Avatars client instead for real base64 payloads:

```bash
python -c "from expressive_avatars.runpod_mimic import RunPodMimicClient; ..."
```

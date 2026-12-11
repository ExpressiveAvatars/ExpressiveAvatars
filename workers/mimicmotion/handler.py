"""RunPod Serverless handler for MimicMotion (pose-guided human video).

Deploy with the sibling Dockerfile. The worker expects:

  {
    "input": {
      "appearance_image": "<url|data-uri|base64>",
      "pose_video": "<url|data-uri|base64>",      # preferred: DWPose color maps
      "motion_video": "<url|data-uri|base64>",    # optional person video
      "pose_precomputed": true,
      "resolution": 576,
      "chunk_size": 16,
      "frames_overlap": 6,
      "denoising_steps": 25,
      "guidance_scale": 2.0,
      "sample_stride": 2,
      "output_frames_per_second": 15,
      "seed": null,
      "checkpoint_version": "v1-1"
    }
  }

Returns {"video_base64": "..."} or {"error": "..."}.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

WORK = Path(os.environ.get("MIMIC_WORK_DIR", "/tmp/mimicmotion"))
CHECKPOINT_DIR = Path(os.environ.get("MIMIC_CHECKPOINT_DIR", "/models"))
REPO_DIR = Path(os.environ.get("MIMIC_REPO_DIR", "/opt/MimicMotion"))


def handler(job: dict[str, Any]) -> dict[str, Any]:
    inp = job.get("input") or {}
    try:
        return _run(inp)
    except Exception as exc:  # noqa: BLE001 — surface to RunPod client
        return {"error": str(exc), "detail": traceback.format_exc()[-2000:]}


def _run(inp: dict[str, Any]) -> dict[str, Any]:
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        appearance = _materialize(inp.get("appearance_image"), folder / "appearance.png")
        pose_video = None
        motion_video = None
        if inp.get("pose_video"):
            pose_video = _materialize(inp["pose_video"], folder / "pose.mp4")
        if inp.get("motion_video"):
            motion_video = _materialize(inp["motion_video"], folder / "motion.mp4")
        if pose_video is None and motion_video is None:
            raise ValueError("Provide pose_video and/or motion_video.")

        out = folder / "output.mp4"
        pose_precomputed = bool(inp.get("pose_precomputed", pose_video is not None))
        _infer_mimicmotion(
            appearance_image=appearance,
            pose_video=pose_video,
            motion_video=motion_video,
            dest=out,
            pose_precomputed=pose_precomputed,
            resolution=int(inp.get("resolution") or 576),
            chunk_size=int(inp.get("chunk_size") or 16),
            frames_overlap=int(inp.get("frames_overlap") or 6),
            denoising_steps=int(inp.get("denoising_steps") or 25),
            guidance_scale=float(inp.get("guidance_scale") or 2.0),
            sample_stride=int(inp.get("sample_stride") or 2),
            output_fps=int(inp.get("output_frames_per_second") or 15),
            seed=inp.get("seed"),
            checkpoint_version=str(inp.get("checkpoint_version") or "v1-1"),
        )
        if not out.is_file() or out.stat().st_size < 32:
            raise RuntimeError("MimicMotion produced no video.")
        return {"video_base64": base64.b64encode(out.read_bytes()).decode("ascii")}


def _materialize(value: Any, dest: Path) -> Path:
    if value is None:
        raise ValueError(f"Missing media for {dest.name}")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Empty media for {dest.name}")
    if text.startswith(("http://", "https://")):
        urlretrieve(text, dest)
        return dest
    if text.startswith("data:"):
        header, _, payload = text.partition(",")
        raw = base64.b64decode(payload)
        suffix = ".bin"
        if "image/" in header:
            suffix = ".png" if "png" in header else ".jpg"
        elif "video/" in header:
            suffix = ".mp4"
        if dest.suffix.lower() not in {".png", ".jpg", ".jpeg", ".mp4", ".webm"}:
            dest = dest.with_suffix(suffix)
        dest.write_bytes(raw)
        return dest
    # Raw base64 or local path inside the worker image.
    path = Path(text)
    if path.is_file():
        shutil.copyfile(path, dest)
        return dest
    dest.write_bytes(base64.b64decode(text))
    return dest


def _infer_mimicmotion(
    *,
    appearance_image: Path,
    pose_video: Path | None,
    motion_video: Path | None,
    dest: Path,
    pose_precomputed: bool,
    resolution: int,
    chunk_size: int,
    frames_overlap: int,
    denoising_steps: int,
    guidance_scale: float,
    sample_stride: int,
    output_fps: int,
    seed: Any,
    checkpoint_version: str,
) -> None:
    """Call MimicMotion. Prefers an installed package; falls back to repo scripts."""
    # Optional override for smoke tests without GPU weights.
    stub = os.environ.get("MIMIC_STUB_OUTPUT")
    if stub and Path(stub).is_file():
        shutil.copyfile(stub, dest)
        return

    try:
        _infer_via_pipeline(
            appearance_image=appearance_image,
            pose_video=pose_video,
            motion_video=motion_video,
            dest=dest,
            pose_precomputed=pose_precomputed,
            resolution=resolution,
            chunk_size=chunk_size,
            frames_overlap=frames_overlap,
            denoising_steps=denoising_steps,
            guidance_scale=guidance_scale,
            sample_stride=sample_stride,
            output_fps=output_fps,
            seed=seed,
            checkpoint_version=checkpoint_version,
        )
    except ImportError:
        _infer_via_cli(
            appearance_image=appearance_image,
            pose_video=pose_video,
            motion_video=motion_video,
            dest=dest,
            resolution=resolution,
            frames_overlap=frames_overlap,
            denoising_steps=denoising_steps,
            guidance_scale=guidance_scale,
            sample_stride=sample_stride,
            output_fps=output_fps,
            seed=seed,
        )


def _infer_via_pipeline(
    *,
    appearance_image: Path,
    pose_video: Path | None,
    motion_video: Path | None,
    dest: Path,
    pose_precomputed: bool,
    resolution: int,
    chunk_size: int,
    frames_overlap: int,
    denoising_steps: int,
    guidance_scale: float,
    sample_stride: int,
    output_fps: int,
    seed: Any,
    checkpoint_version: str,
) -> None:
    import numpy as np
    import torch

    # MimicMotion is expected at REPO_DIR (cloned in the Docker image).
    import sys

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    from mimicmotion.utils.geglu_patch import patch_geglu_inplace  # type: ignore
    from mimicmotion.utils.loader import create_pipeline  # type: ignore
    from mimicmotion.utils.utils import save_to_mp4  # type: ignore
    from inference import preprocess, run_pipeline  # type: ignore

    patch_geglu_inplace()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = _checkpoint_path(checkpoint_version)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Missing MimicMotion checkpoint at {ckpt}. "
            "Mount a network volume on /models with MimicMotion_1-1.pth."
        )
    base_model_path = _resolve_svd_base_model()

    from types import SimpleNamespace

    infer_config = SimpleNamespace(
        base_model_path=base_model_path,
        ckpt_path=str(ckpt),
        test_case=[],
    )
    pipeline = create_pipeline(infer_config, device)

    ref_video = pose_video if (pose_precomputed and pose_video is not None) else (motion_video or pose_video)
    if ref_video is None:
        raise ValueError("No video available for MimicMotion preprocess.")

    if pose_precomputed and pose_video is not None:
        pose_pixels, image_pixels = _preprocess_precomputed(
            pose_video, appearance_image, resolution=resolution, sample_stride=sample_stride
        )
    else:
        pose_pixels, image_pixels = preprocess(
            str(ref_video), str(appearance_image), resolution=resolution, sample_stride=sample_stride
        )

    task = SimpleNamespace(
        seed=int(seed) if seed is not None else 42,
        num_frames=chunk_size,
        frames_overlap=frames_overlap,
        noise_aug_strength=0.0,
        num_inference_steps=denoising_steps,
        guidance_scale=guidance_scale,
        fps=output_fps,
        resolution=resolution,
        sample_stride=sample_stride,
    )
    frames = run_pipeline(pipeline, image_pixels, pose_pixels, device, task)
    # run_pipeline returns uint8 frames shaped (T, H, W, C) or (C, T, H, W) depending on version.
    if hasattr(frames, "numpy"):
        frames = frames.numpy()
    frames = np.asarray(frames)
    if frames.ndim == 4 and frames.shape[0] in (1, 3) and frames.shape[-1] not in (3, 4):
        # (C, T, H, W) -> (T, H, W, C)
        frames = np.transpose(frames, (1, 2, 3, 0))
    save_to_mp4(frames, str(dest), fps=output_fps)


def _preprocess_precomputed(pose_video: Path, appearance_image: Path, *, resolution: int, sample_stride: int):
    """Load DWPose-colored pose frames directly (skip detector)."""
    import math

    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms.functional import center_crop, pil_to_tensor, resize

    ASPECT_RATIO = 16 / 9  # MimicMotion default landscape-safe crop helper; portrait refs override below

    image = Image.open(appearance_image).convert("RGB")
    image_pixels = pil_to_tensor(image)
    h, w = image_pixels.shape[-2:]
    if h > w:
        w_target, h_target = resolution, int(resolution / (9 / 16) // 64) * 64
    else:
        w_target, h_target = int(resolution / ASPECT_RATIO // 64) * 64, resolution
    h_w_ratio = float(h) / float(w)
    if h_w_ratio < h_target / w_target:
        h_resize, w_resize = h_target, int(math.ceil(h_target / h_w_ratio))
    else:
        h_resize, w_resize = int(math.ceil(w_target * h_w_ratio)), w_target
    image_pixels = resize(image_pixels, [h_resize, w_resize], antialias=None)
    image_pixels = center_crop(image_pixels, [h_target, w_target])
    image_np = image_pixels.permute((1, 2, 0)).numpy()

    pose_frames = _read_video_rgb(pose_video, sample_stride=sample_stride)
    resized = []
    for frame in pose_frames:
        pil = Image.fromarray(frame)
        tensor = pil_to_tensor(pil)
        tensor = resize(tensor, [h_resize, w_resize], antialias=None)
        tensor = center_crop(tensor, [h_target, w_target])
        resized.append(tensor.permute((1, 2, 0)).numpy())
    # MimicMotion prepends the reference-image pose; without DWPose, duplicate first frame.
    pose_pixels = np.concatenate([np.expand_dims(resized[0], 0), np.stack(resized)], axis=0)
    image_batch = np.transpose(np.expand_dims(image_np, 0), (0, 3, 1, 2))
    return (
        torch.from_numpy(pose_pixels.copy()) / 127.5 - 1,
        torch.from_numpy(image_batch) / 127.5 - 1,
    )


def _read_video_rgb(path: Path, *, sample_stride: int = 1) -> list:
    import numpy as np

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
            str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0 or "x" not in (probe.stdout or ""):
        raise RuntimeError(f"Could not probe pose video: {path}")
    width_s, height_s = probe.stdout.strip().split("x")
    width, height = int(width_s), int(height_s)
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True, check=False,
    )
    if raw.returncode != 0:
        raise RuntimeError("ffmpeg could not decode pose video.")
    frame_size = width * height * 3
    blob = raw.stdout
    frames = []
    for i in range(0, len(blob) // frame_size):
        if sample_stride > 1 and (i % sample_stride) != 0:
            continue
        chunk = blob[i * frame_size : (i + 1) * frame_size]
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy())
    if not frames:
        raise RuntimeError("Pose video had no frames.")
    return frames


def _infer_via_cli(
    *,
    appearance_image: Path,
    pose_video: Path | None,
    motion_video: Path | None,
    dest: Path,
    resolution: int,
    frames_overlap: int,
    denoising_steps: int,
    guidance_scale: float,
    sample_stride: int,
    output_fps: int,
    seed: Any,
) -> None:
    script = REPO_DIR / "inference.py"
    if not script.is_file():
        raise ImportError(
            "MimicMotion is not installed in this worker image. "
            "Build workers/mimicmotion/Dockerfile or set MIMIC_STUB_OUTPUT for tests."
        )
    ref_video = motion_video or pose_video
    config = dest.parent / "infer.yaml"
    config.write_text(
        "\n".join(
            [
                f"base_model_path: {CHECKPOINT_DIR / 'SVD' / 'stable-video-diffusion-img2vid-xt-1-1'}",
                f"ckpt_path: {_checkpoint_path('v1-1')}",
                "test_case:",
                "  - ref_video_path: " + str(ref_video),
                "    ref_image_path: " + str(appearance_image),
                f"    resolution: {resolution}",
                f"    frames_overlap: {frames_overlap}",
                f"    num_inference_steps: {denoising_steps}",
                f"    guidance_scale: {guidance_scale}",
                f"    sample_stride: {sample_stride}",
                f"    fps: {output_fps}",
                f"    seed: {int(seed) if seed is not None else 42}",
            ]
        )
        + "\n"
    )
    out_dir = dest.parent / "outs"
    out_dir.mkdir(exist_ok=True)
    completed = subprocess.run(
        ["python", str(script), "--inference_config", str(config), "--output_dir", str(out_dir)],
        cwd=str(REPO_DIR),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or b"").decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(detail or "MimicMotion inference.py failed.")
    videos = sorted(out_dir.glob("*.mp4"))
    if not videos:
        raise RuntimeError("MimicMotion CLI wrote no mp4.")
    shutil.copyfile(videos[-1], dest)


def _checkpoint_path(version: str) -> Path:
    name = "MimicMotion_1-1.pth" if version in {"v1-1", "v1.1", "1-1"} else "MimicMotion.pth"
    path = CHECKPOINT_DIR / name
    if not path.is_file():
        # Allow either layout.
        alt = CHECKPOINT_DIR / "MimicMotion" / name
        if alt.is_file():
            return alt
    return path


def _resolve_svd_base_model() -> str:
    """Return a local SVD directory only if it looks complete; else Hub id or error."""
    candidates = [
        CHECKPOINT_DIR / "SVD" / "stable-video-diffusion-img2vid-xt-1-1",
        CHECKPOINT_DIR / "stable-video-diffusion-img2vid-xt-1-1",
    ]
    for path in candidates:
        # Diffusers expects config.json at the model root (or loads via subfolders).
        if (path / "model_index.json").is_file() or (path / "unet" / "config.json").is_file():
            return str(path)
        if path.is_dir():
            raise FileNotFoundError(
                f"Found incomplete SVD directory at {path} (missing model_index.json / unet/config.json). "
                "Download the full stabilityai/stable-video-diffusion-img2vid-xt-1-1 tree into that folder, "
                "or delete the empty directory so the worker can pull from Hugging Face when the pod has network."
            )
    # No local dir: use Hub id (requires outbound network on the worker).
    return "stabilityai/stable-video-diffusion-img2vid-xt-1-1"



if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})

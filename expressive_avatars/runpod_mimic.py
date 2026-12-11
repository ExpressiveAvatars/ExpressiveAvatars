"""RunPod Serverless client for MimicMotion pose-guided plates.

Contract with workers/mimicmotion/handler.py:

  input:
    appearance_image: URL, local path, or data URI / raw base64
    pose_video:       planned DWPose skeleton MP4 (preferred)
    motion_video:     optional person-motion MP4 (DWPose extracted on worker)
    resolution, chunk_size, frames_overlap, denoising_steps, guidance_scale,
    sample_stride, output_frames_per_second, seed, checkpoint_version
    pose_precomputed: true when pose_video is already a DWPose color map

  output:
    video_url | video_base64 | output
"""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

API_ROOT = "https://api.runpod.ai/v2"


class RunPodMimicError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0) -> None:
        self.status = status
        super().__init__(message)


class RunPodMimicClient:
    def __init__(
        self,
        api_key: str,
        endpoint_id: str,
        *,
        base_url: str = API_ROOT,
        timeout_seconds: int = 900,
        poll_seconds: float = 5.0,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.endpoint_id = (endpoint_id or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        if not self.api_key:
            raise RunPodMimicError("RUNPOD_API_KEY is not set.")
        if not self.endpoint_id:
            raise RunPodMimicError("RUNPOD_MIMIC_ENDPOINT_ID is not set.")

    def render(
        self,
        *,
        appearance_image: str | Path,
        pose_video: str | Path | None = None,
        motion_video: str | Path | None = None,
        dest: Path,
        resolution: int = 576,
        chunk_size: int = 16,
        frames_overlap: int = 6,
        denoising_steps: int = 25,
        guidance_scale: float = 2.0,
        sample_stride: int = 2,
        output_frames_per_second: int = 15,
        seed: int | None = None,
        checkpoint_version: str = "v1-1",
        pose_precomputed: bool = True,
        sync: bool = False,
    ) -> Path:
        """Submit a MimicMotion job and write the resulting plate to `dest`."""
        if pose_video is None and motion_video is None:
            raise RunPodMimicError("Provide pose_video and/or motion_video.")
        payload: dict[str, Any] = {
            "appearance_image": _encode_media(appearance_image),
            "resolution": int(resolution),
            "chunk_size": int(chunk_size),
            "frames_overlap": int(frames_overlap),
            "denoising_steps": int(denoising_steps),
            "guidance_scale": float(guidance_scale),
            "sample_stride": int(sample_stride),
            "output_frames_per_second": int(output_frames_per_second),
            "checkpoint_version": checkpoint_version,
            "pose_precomputed": bool(pose_precomputed and pose_video is not None),
        }
        if pose_video is not None:
            payload["pose_video"] = _encode_media(pose_video)
        if motion_video is not None:
            payload["motion_video"] = _encode_media(motion_video)
        if seed is not None:
            payload["seed"] = int(seed)

        if sync:
            result = self._runsync(payload)
        else:
            result = self._run_and_poll(payload)
        return _save_output(result, dest)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, action: str) -> str:
        return f"{self.base_url}/{self.endpoint_id}/{action}"

    def _runsync(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            self._endpoint("runsync"),
            headers=self._headers(),
            json={"input": payload},
            timeout=min(self.timeout_seconds, 300),
        )
        return self._parse_job(response)

    def _run_and_poll(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            self._endpoint("run"),
            headers=self._headers(),
            json={"input": payload},
            timeout=60,
        )
        data = self._parse_job(response, allow_in_progress=True)
        job_id = data.get("id")
        if not job_id:
            if data.get("output") is not None:
                return data
            raise RunPodMimicError("RunPod did not return a job id.", status=response.status_code)
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            status = data.get("status")
            if status in {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}:
                if status != "COMPLETED":
                    raise RunPodMimicError(
                        _job_error(data) or f"RunPod MimicMotion job {status}.",
                        status=response.status_code,
                    )
                return data
            time.sleep(self.poll_seconds)
            response = requests.get(
                self._endpoint(f"status/{job_id}"),
                headers=self._headers(),
                timeout=60,
            )
            data = self._parse_job(response, allow_in_progress=True)
        raise RunPodMimicError(f"RunPod MimicMotion timed out after {self.timeout_seconds}s.")

    def _parse_job(self, response: requests.Response, *, allow_in_progress: bool = False) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise RunPodMimicError(
                f"RunPod returned non-JSON ({response.status_code}).",
                status=response.status_code,
            ) from exc
        if response.status_code >= 400:
            raise RunPodMimicError(
                data.get("error") or data.get("message") or f"HTTP {response.status_code}",
                status=response.status_code,
            )
        status = data.get("status")
        if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
            raise RunPodMimicError(_job_error(data) or f"RunPod job {status}.", status=response.status_code)
        if status == "COMPLETED" or data.get("output") is not None:
            return data
        if allow_in_progress and status in {None, "IN_QUEUE", "IN_PROGRESS", "RUNNING"}:
            return data
        if status is None and "output" not in data:
            # Some workers return the payload directly.
            return {"status": "COMPLETED", "output": data}
        raise RunPodMimicError(
            f"Unexpected RunPod status {status!r}.",
            status=response.status_code,
        )


def _job_error(data: dict[str, Any]) -> str:
    err = data.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    output = data.get("output")
    if isinstance(output, dict):
        for key in ("error", "message", "detail"):
            value = output.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _encode_media(value: str | Path) -> str:
    text = str(value).strip()
    if not text:
        raise RunPodMimicError("Empty media path.")
    if text.startswith(("http://", "https://", "data:")):
        return text
    path = Path(text)
    if not path.is_file():
        raise RunPodMimicError(f"Media file not found: {path}")
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _save_output(job: dict[str, Any], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    output = job.get("output")
    if output is None:
        raise RunPodMimicError("RunPod job completed without output.")
    if isinstance(output, str):
        _write_string_payload(output, dest)
        return dest
    if isinstance(output, dict):
        for key in ("video_base64", "video", "mp4_base64", "file_base64"):
            if output.get(key):
                _write_string_payload(str(output[key]), dest)
                return dest
        for key in ("video_url", "url", "output", "result"):
            url = output.get(key)
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                _download(url, dest)
                return dest
            if isinstance(url, str) and (url.startswith("data:") or _looks_base64(url)):
                _write_string_payload(url, dest)
                return dest
    raise RunPodMimicError(f"Unrecognized MimicMotion output shape: {type(output).__name__}")


def _write_string_payload(value: str, dest: Path) -> None:
    text = value.strip()
    if text.startswith(("http://", "https://")):
        _download(text, dest)
        return
    if text.startswith("data:"):
        _, _, payload = text.partition(",")
        dest.write_bytes(base64.b64decode(payload))
        return
    dest.write_bytes(base64.b64decode(text))


def _download(url: str, dest: Path) -> None:
    response = requests.get(url, timeout=120)
    if response.status_code >= 400:
        raise RunPodMimicError(f"Could not download result ({response.status_code}): {url}")
    dest.write_bytes(response.content)


def _looks_base64(value: str) -> bool:
    if len(value) < 64:
        return False
    # Avoid treating relative paths or short tokens as base64.
    parsed = urlparse(value)
    if parsed.scheme and parsed.scheme not in {"data"}:
        return False
    sample = value[:80].replace("\n", "")
    return all(ch.isalnum() or ch in "+/=" for ch in sample)

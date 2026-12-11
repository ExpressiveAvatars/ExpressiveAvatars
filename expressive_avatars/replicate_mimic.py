"""Replicate-hosted MimicMotion client (zsxkib/mimic-motion).

Replaces the self-hosted RunPod worker for RENDERER=mimic. Replicate always
runs DWPose on `motion_video` (no pose_precomputed flag), so pass a person
or person-like motion clip when possible; planned DWPose maps are best-effort.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

API_ROOT = "https://api.replicate.com/v1"
DEFAULT_MODEL = "zsxkib/mimic-motion"


class ReplicateMimicError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0) -> None:
        self.status = status
        super().__init__(message)


class ReplicateMimicClient:
    def __init__(
        self,
        api_token: str,
        *,
        model: str = DEFAULT_MODEL,
        version: str = "",
        base_url: str = API_ROOT,
        timeout_seconds: int = 900,
        poll_seconds: float = 5.0,
    ) -> None:
        self.api_token = (api_token or "").strip()
        self.model = (model or DEFAULT_MODEL).strip()
        self.version = (version or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        if not self.api_token:
            raise ReplicateMimicError("REPLICATE_API_TOKEN is not set.")

    def render(
        self,
        *,
        appearance_image: str | Path,
        motion_video: str | Path,
        dest: Path,
        resolution: int = 576,
        chunk_size: int = 16,
        frames_overlap: int = 6,
        denoising_steps: int = 25,
        guidance_scale: float = 2.0,
        sample_stride: int = 2,
        output_frames_per_second: int = 15,
        noise_strength: float = 0.0,
        seed: int | None = None,
        checkpoint_version: str = "v1-1",
    ) -> Path:
        """Submit MimicMotion on Replicate and write the resulting plate to `dest`."""
        payload: dict[str, Any] = {
            "appearance_image": _upload_or_data_uri(self, appearance_image),
            "motion_video": _upload_or_data_uri(self, motion_video),
            "resolution": int(resolution),
            "chunk_size": int(chunk_size),
            "frames_overlap": int(frames_overlap),
            "denoising_steps": int(denoising_steps),
            "guidance_scale": float(guidance_scale),
            "sample_stride": int(sample_stride),
            "output_frames_per_second": int(output_frames_per_second),
            "noise_strength": float(noise_strength),
            "checkpoint_version": checkpoint_version,
        }
        if seed is not None:
            payload["seed"] = int(seed)

        prediction = self._create_prediction(payload)
        prediction = self._wait(prediction)
        return _save_output(prediction, dest)

    def _headers(self, *, json_body: bool = True) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_token}"}
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _resolve_version(self) -> str:
        """Return an explicit model version hash.

        Some Replicate models (including zsxkib/mimic-motion) 404 on
        POST /v1/models/{owner}/{name}/predictions, so we always create via
        POST /v1/predictions with a version id.
        """
        if self.version:
            return self.version
        response = requests.get(
            f"{self.base_url}/models/{self.model}",
            headers=self._headers(json_body=False),
            timeout=60,
        )
        data = self._parse(response, allow_in_progress=True)
        latest = data.get("latest_version") if isinstance(data, dict) else None
        version_id = latest.get("id") if isinstance(latest, dict) else None
        if isinstance(version_id, str) and version_id.strip():
            self.version = version_id.strip()
            return self.version
        raise ReplicateMimicError(
            f"Could not resolve a version for Replicate model {self.model!r}."
        )

    def _create_prediction(self, input_payload: dict[str, Any]) -> dict[str, Any]:
        version = self._resolve_version()
        response = requests.post(
            f"{self.base_url}/predictions",
            headers=self._headers(),
            json={"version": version, "input": input_payload},
            timeout=120,
        )
        return self._parse(response, allow_in_progress=True)

    def _wait(self, prediction: dict[str, Any]) -> dict[str, Any]:
        status = prediction.get("status")
        if status == "succeeded":
            return prediction
        if status in {"failed", "canceled"}:
            raise ReplicateMimicError(_prediction_error(prediction) or f"Replicate job {status}.")

        pred_id = prediction.get("id")
        if not pred_id:
            raise ReplicateMimicError("Replicate did not return a prediction id.")

        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            response = requests.get(
                f"{self.base_url}/predictions/{pred_id}",
                headers=self._headers(json_body=False),
                timeout=60,
            )
            prediction = self._parse(response, allow_in_progress=True)
            status = prediction.get("status")
            if status == "succeeded":
                return prediction
            if status in {"failed", "canceled"}:
                raise ReplicateMimicError(
                    _prediction_error(prediction) or f"Replicate job {status}."
                )
            time.sleep(self.poll_seconds)
        raise ReplicateMimicError(f"Replicate MimicMotion timed out after {self.timeout_seconds}s.")

    def _parse(self, response: requests.Response, *, allow_in_progress: bool = False) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise ReplicateMimicError(
                f"Replicate returned non-JSON ({response.status_code}).",
                status=response.status_code,
            ) from exc
        if response.status_code >= 400:
            detail = data.get("detail") or data.get("error") or data.get("title")
            if isinstance(detail, list):
                detail = "; ".join(str(item) for item in detail)
            raise ReplicateMimicError(
                str(detail or f"HTTP {response.status_code}"),
                status=response.status_code,
            )
        status = data.get("status")
        if status == "succeeded" or data.get("output") is not None:
            return data
        if allow_in_progress and status in {
            None,
            "starting",
            "processing",
            "queued",
        }:
            return data
        if status in {"failed", "canceled"}:
            raise ReplicateMimicError(_prediction_error(data) or f"Replicate job {status}.")
        raise ReplicateMimicError(f"Unexpected Replicate status {status!r}.")

    def upload_file(self, path: Path) -> str:
        """Upload a local file to Replicate and return a URL the model can fetch."""
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as handle:
            response = requests.post(
                f"{self.base_url}/files",
                headers={"Authorization": f"Bearer {self.api_token}"},
                files={"content": (path.name, handle, mime)},
                timeout=300,
            )
        data = self._parse(response, allow_in_progress=True)
        urls = data.get("urls") if isinstance(data.get("urls"), dict) else {}
        get_url = urls.get("get") if isinstance(urls, dict) else None
        if isinstance(get_url, str) and get_url.startswith("http"):
            return get_url
        # Older/newer shapes.
        for key in ("url", "serve_url", "download_url"):
            value = data.get(key)
            if isinstance(value, str) and value.startswith("http"):
                return value
        raise ReplicateMimicError("Replicate file upload did not return a usable URL.")


def _upload_or_data_uri(client: ReplicateMimicClient, value: str | Path) -> str:
    text = str(value).strip()
    if not text:
        raise ReplicateMimicError("Empty media path.")
    if text.startswith(("http://", "https://", "data:")):
        return text
    path = Path(text)
    if not path.is_file():
        raise ReplicateMimicError(f"Media file not found: {path}")
    # Large videos: upload. Small stills: data URI is fine.
    if path.stat().st_size > 1_500_000 or path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}:
        return client.upload_file(path)
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _prediction_error(data: dict[str, Any]) -> str:
    err = data.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    detail = data.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    logs = data.get("logs")
    if isinstance(logs, str) and logs.strip():
        # Last non-empty line is usually the useful traceback tip.
        lines = [line.strip() for line in logs.splitlines() if line.strip()]
        if lines:
            return lines[-1][:500]
    return ""


def _save_output(prediction: dict[str, Any], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    output = prediction.get("output")
    if output is None:
        raise ReplicateMimicError("Replicate job completed without output.")
    if isinstance(output, list) and output:
        output = output[0]
    if isinstance(output, str):
        if output.startswith(("http://", "https://")):
            _download(output, dest)
            return dest
        if output.startswith("data:"):
            _, _, payload = output.partition(",")
            dest.write_bytes(base64.b64decode(payload))
            return dest
        dest.write_bytes(base64.b64decode(output))
        return dest
    raise ReplicateMimicError(f"Unrecognized Replicate output shape: {type(output).__name__}")


def _download(url: str, dest: Path) -> None:
    response = requests.get(url, timeout=180)
    if response.status_code >= 400:
        raise ReplicateMimicError(f"Could not download result ({response.status_code}): {url}")
    dest.write_bytes(response.content)

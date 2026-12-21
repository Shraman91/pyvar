"""Model weight registry and safe lazy downloader for pyvar.

Supports football-specialized YOLO11 weights (player/GK/referee, ball,
29-keypoint pitch calibration) and YOLOv8-pose, with graceful fallback
to local COCO models if offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import logging
import requests

logger = logging.getLogger("pyvar.models")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a downloadable model weight file."""

    key: str
    filename: str
    url: str
    description: str
    approx_mb: float


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "player": ModelSpec(
        key="player",
        filename="yolo-football-player-detection.pt",
        url="https://huggingface.co/martinjolif/yolo-football-player-detection/resolve/main/yolo-football-player-detection.pt",
        description="YOLO11m fine-tuned on football (player, goalkeeper, referee, ball)",
        approx_mb=38.7,
    ),
    "ball": ModelSpec(
        key="ball",
        filename="yolo-football-ball-detection.pt",
        url="https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/main/yolo-football-ball-detection.pt",
        description="YOLO11n fine-tuned specifically for football ball detection",
        approx_mb=5.3,
    ),
    "pitch_keypoints": ModelSpec(
        key="pitch_keypoints",
        filename="soccana-keypoint.pt",
        url="https://huggingface.co/Adit-jain/Soccana_Keypoint/resolve/main/Model/weights/best.pt",
        description="YOLO11-pose 29-keypoint football pitch calibration model (SoccerNet)",
        approx_mb=81.7,
    ),
    "pose": ModelSpec(
        key="pose",
        filename="yolov8n-pose.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt",
        description="YOLOv8n human pose estimator (17 COCO keypoints for Law 11 body parts)",
        approx_mb=6.5,
    ),
}


def resolve_model_path(
    key: str,
    configured_path: Optional[str] = None,
    auto_download: bool = True,
    timeout: int = 120,
) -> Optional[Path]:
    """Return local path to a model weight file, downloading if absent and permitted."""
    if configured_path:
        cfg_p = Path(configured_path)
        if not cfg_p.is_absolute():
            cfg_p = PROJECT_ROOT / cfg_p
        if cfg_p.exists() and cfg_p.stat().st_size > 100_000:
            return cfg_p

    spec = MODEL_REGISTRY.get(key)
    if spec is None:
        return None

    target = MODELS_DIR / spec.filename
    if target.exists() and target.stat().st_size > 100_000:
        return target

    # Also check legacy root path for ultralytics defaults
    root_alt = PROJECT_ROOT / spec.filename
    if root_alt.exists() and root_alt.stat().st_size > 100_000:
        return root_alt

    if not auto_download:
        return None

    try:
        download_model(spec, target, timeout=timeout)
        return target
    except Exception as exc:
        logger.warning("Could not download model '%s' (%s): %s", key, spec.filename, exc)
        return None


def download_model(spec: ModelSpec, dest: Path, timeout: int = 120) -> Path:
    """Stream-download a model weight file atomically via a .part temp file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s (~%.1f MB) -> %s", spec.filename, spec.approx_mb, dest)

    with requests.get(spec.url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    tmp.replace(dest)
    logger.info("Downloaded %s (%.1f MB)", spec.filename, dest.stat().st_size / (1024 * 1024))
    return dest


def get_models_status() -> Dict[str, dict]:
    """Return installation status of all registered models for health/UI endpoints."""
    status: Dict[str, dict] = {}
    for key, spec in MODEL_REGISTRY.items():
        path = MODELS_DIR / spec.filename
        alt = PROJECT_ROOT / spec.filename
        found = path if path.exists() else (alt if alt.exists() else None)
        status[key] = {
            "filename": spec.filename,
            "description": spec.description,
            "available": found is not None,
            "size_mb": round(found.stat().st_size / (1024 * 1024), 2) if found else spec.approx_mb,
            "path": str(found) if found else None,
        }
    return status

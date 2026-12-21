"""Automatic 29-keypoint football pitch detector using YOLO11-pose (Soccana / SoccerNet).

Maps the 29 verified SoccerNet/Soccana keypoint indices directly onto standard
FIFA 105m x 68m pitch coordinates aligned with top-down broadcast orientation:
    X: 0.0 (left goal line)  -> 105.0 (right goal line)
    Y: 0.0 (far/top touchline) -> 68.0 (near/bottom touchline)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import logging
import numpy as np

from config import DetectionConfig, PitchConfig
from utils.models import resolve_model_path

logger = logging.getLogger("pyvar.pitch_keypoints")

# Exact index order matching Adit-jain/Soccana_Keypoint (verified against keypoint_constants.py)
KEYPOINT_NAMES: Dict[int, str] = {
    0: "sideline_top_left",
    1: "big_rect_left_top_pt1",
    2: "big_rect_left_top_pt2",
    3: "big_rect_left_bottom_pt1",
    4: "big_rect_left_bottom_pt2",
    5: "small_rect_left_top_pt1",
    6: "small_rect_left_top_pt2",
    7: "small_rect_left_bottom_pt1",
    8: "small_rect_left_bottom_pt2",
    9: "sideline_bottom_left",
    10: "left_semicircle_right",
    11: "center_line_top",
    12: "center_line_bottom",
    13: "center_circle_top",
    14: "center_circle_bottom",
    15: "field_center",
    16: "sideline_top_right",
    17: "big_rect_right_top_pt1",
    18: "big_rect_right_top_pt2",
    19: "big_rect_right_bottom_pt1",
    20: "big_rect_right_bottom_pt2",
    21: "small_rect_right_top_pt1",
    22: "small_rect_right_top_pt2",
    23: "small_rect_right_bottom_pt1",
    24: "small_rect_right_bottom_pt2",
    25: "sideline_bottom_right",
    26: "right_semicircle_left",
    27: "center_circle_left",
    28: "center_circle_right",
}


def build_fifa_29_keypoints(pitch: Optional[PitchConfig] = None) -> Dict[int, Tuple[float, float]]:
    """Build exact 29-keypoint FIFA metric lookup (top-down: y=0 far, y=W near)."""
    cfg = pitch or PitchConfig()
    L = cfg.pitch_length
    W = cfg.pitch_width
    yc = W / 2.0
    pb_l = cfg.penalty_box_length
    pb_y1 = yc - cfg.penalty_box_width / 2.0
    pb_y2 = yc + cfg.penalty_box_width / 2.0
    gb_l = cfg.goal_box_length
    gb_y1 = yc - cfg.goal_box_width / 2.0
    gb_y2 = yc + cfg.goal_box_width / 2.0
    r = cfg.center_circle_radius
    ps = cfg.penalty_spot_dist

    return {
        0: (0.0, 0.0),
        1: (0.0, pb_y1),
        2: (pb_l, pb_y1),
        3: (0.0, pb_y2),
        4: (pb_l, pb_y2),
        5: (0.0, gb_y1),
        6: (gb_l, gb_y1),
        7: (0.0, gb_y2),
        8: (gb_l, gb_y2),
        9: (0.0, W),
        10: (ps + r, yc),
        11: (L / 2.0, 0.0),
        12: (L / 2.0, W),
        13: (L / 2.0, yc - r),
        14: (L / 2.0, yc + r),
        15: (L / 2.0, yc),
        16: (L, 0.0),
        17: (L, pb_y1),
        18: (L - pb_l, pb_y1),
        19: (L, pb_y2),
        20: (L - pb_l, pb_y2),
        21: (L, gb_y1),
        22: (L - gb_l, gb_y1),
        23: (L, gb_y2),
        24: (L - gb_l, gb_y2),
        25: (L, W),
        26: (L - ps - r, yc),
        27: (L / 2.0 - r, yc),
        28: (L / 2.0 + r, yc),
    }


@dataclass
class DetectedKeypoint:
    """Single detected pitch keypoint matched to a FIFA metric coordinate."""

    index: int
    name: str
    image_xy: Tuple[float, float]
    pitch_xy: Tuple[float, float]
    confidence: float


class PitchKeypointDetector:
    """Detects soccer pitch keypoints and produces calibrated correspondences."""

    def __init__(
        self,
        detection_config: Optional[DetectionConfig] = None,
        pitch_config: Optional[PitchConfig] = None,
    ):
        self.det_config = detection_config or DetectionConfig()
        self.pitch_config = pitch_config or PitchConfig()
        self.template = build_fifa_29_keypoints(self.pitch_config)
        self._model = None
        self._device = "cpu"
        self._initialized = False

    @property
    def available(self) -> bool:
        return self._ensure_model()

    def _ensure_model(self) -> bool:
        if self._initialized:
            return self._model is not None
        self._initialized = True
        try:
            import torch
            from ultralytics import YOLO

            path = resolve_model_path(
                "pitch_keypoints",
                configured_path=self.det_config.pitch_keypoint_model_path,
                auto_download=self.det_config.auto_download_models,
            )
            if path is None:
                logger.warning("Pitch keypoint model unavailable; auto-calibration disabled.")
                return False
            device = self.det_config.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._model = YOLO(str(path))
            logger.info("Loaded pitch keypoint model '%s' on '%s'", path.name, device)
            return True
        except Exception as exc:
            logger.warning("Failed to load pitch keypoint model: %s", exc)
            return False

    def detect_keypoints(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> List[DetectedKeypoint]:
        """Run 29-keypoint pose model on a broadcast frame and return confident landmarks."""
        if not self._ensure_model():
            return []
        thr = conf_threshold if conf_threshold is not None else self.pitch_config.min_keypoint_confidence
        h, w = frame_bgr.shape[:2]

        try:
            results = self._model(
                frame_bgr,
                conf=0.25,
                imgsz=640,
                device=self._device,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("Pitch keypoint inference failed: %s", exc)
            return []

        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return []

        # Pick highest-confidence pitch instance
        kps_data = results[0].keypoints.data.cpu().numpy()  # (N, 29, 3)
        best_idx = 0
        if results[0].boxes is not None and len(results[0].boxes) > 1:
            confs = results[0].boxes.conf.cpu().numpy()
            best_idx = int(np.argmax(confs))

        kps = kps_data[best_idx]
        matched: List[DetectedKeypoint] = []
        for idx in range(min(len(kps), 29)):
            kx, ky, kc = float(kps[idx][0]), float(kps[idx][1]), float(kps[idx][2])
            if kc < thr:
                continue
            # Ignore out-of-frame predictions (pose heads sometimes clamp far points to edges)
            if kx < 2.0 or ky < 2.0 or kx > w - 2.0 or ky > h - 2.0:
                continue
            if idx not in self.template:
                continue
            matched.append(
                DetectedKeypoint(
                    index=idx,
                    name=KEYPOINT_NAMES.get(idx, f"kp_{idx}"),
                    image_xy=(kx, ky),
                    pitch_xy=self.template[idx],
                    confidence=kc,
                )
            )
        return matched

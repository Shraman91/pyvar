"""Homography estimation, geometric validation, propagation, and metric projection.

Top-down broadcast-aligned FIFA coordinate convention (meters):
    X in [0, 105.0] -> left goal line (0) to right goal line (105)
    Y in [0, 68.0]  -> far/top touchline (0) to near/bottom touchline (68)
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import logging
import cv2
import numpy as np

from config import PitchConfig

logger = logging.getLogger("pyvar.homography")


def get_standard_pitch_landmarks(
    side: str = "right",
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> Dict[str, Tuple[float, float]]:
    """Return named FIFA pitch landmarks in meters (y=0 far touchline, y=68 near touchline)."""
    pb_len = 16.5
    pb_w = 40.32
    gb_len = 5.5
    gb_w = 18.32
    r = 9.15
    y_center = pitch_width / 2.0  # 34.0
    pb_y_top = y_center - pb_w / 2.0  # 13.84 (far side)
    pb_y_bot = y_center + pb_w / 2.0  # 54.16 (near side)
    gb_y_top = y_center - gb_w / 2.0  # 24.84
    gb_y_bot = y_center + gb_w / 2.0  # 43.16
    mid_x = pitch_length / 2.0

    common = {
        "halfway_top": (mid_x, 0.0),
        "halfway_bot": (mid_x, pitch_width),
        "center_spot": (mid_x, y_center),
        "center_circle_top": (mid_x, y_center - r),
        "center_circle_bot": (mid_x, y_center + r),
        "center_circle_left": (mid_x - r, y_center),
        "center_circle_right": (mid_x + r, y_center),
        "corner_tl": (0.0, 0.0),
        "corner_bl": (0.0, pitch_width),
        "corner_tr": (pitch_length, 0.0),
        "corner_br": (pitch_length, pitch_width),
    }

    if side.lower() == "right":
        goal_x = pitch_length
        pb_x = goal_x - pb_len
        gb_x = goal_x - gb_len
        side_pts = {
            "pb_top_goal": (goal_x, pb_y_top),
            "pb_top_outer": (pb_x, pb_y_top),
            "pb_bot_outer": (pb_x, pb_y_bot),
            "pb_bot_goal": (goal_x, pb_y_bot),
            "gb_top_goal": (goal_x, gb_y_top),
            "gb_top_outer": (gb_x, gb_y_top),
            "gb_bot_outer": (gb_x, gb_y_bot),
            "gb_bot_goal": (goal_x, gb_y_bot),
            "penalty_spot": (goal_x - 11.0, y_center),
            "penalty_arc_apex": (goal_x - 11.0 - r, y_center),
        }
    else:
        goal_x = 0.0
        pb_x = pb_len
        gb_x = gb_len
        side_pts = {
            "pb_top_goal": (goal_x, pb_y_top),
            "pb_top_outer": (pb_x, pb_y_top),
            "pb_bot_outer": (pb_x, pb_y_bot),
            "pb_bot_goal": (goal_x, pb_y_bot),
            "gb_top_goal": (goal_x, gb_y_top),
            "gb_top_outer": (gb_x, gb_y_top),
            "gb_bot_outer": (gb_x, gb_y_bot),
            "gb_bot_goal": (goal_x, gb_y_bot),
            "penalty_spot": (11.0, y_center),
            "penalty_arc_apex": (11.0 + r, y_center),
        }
    return {**common, **side_pts}


def get_penalty_box_corners(side: str = "right") -> np.ndarray:
    """Return 4 corners of penalty box: [top_outer, top_goal, bot_goal, bot_outer]."""
    lm = get_standard_pitch_landmarks(side=side)
    return np.array(
        [
            lm["pb_top_outer"],
            lm["pb_top_goal"],
            lm["pb_bot_goal"],
            lm["pb_bot_outer"],
        ],
        dtype=np.float32,
    )


def get_all_named_landmarks(pitch_length: float = 105.0, pitch_width: float = 68.0) -> List[dict]:
    """Return full clickable landmark catalog for manual calibration UI."""
    from .keypoint_detector import KEYPOINT_NAMES, build_fifa_29_keypoints

    cfg = PitchConfig(pitch_length=pitch_length, pitch_width=pitch_width)
    coords = build_fifa_29_keypoints(cfg)
    labels = {
        0: "Top-Left Corner",
        1: "L Penalty Box Top-Goal",
        2: "L Penalty Box Top-18y",
        3: "L Penalty Box Bot-Goal",
        4: "L Penalty Box Bot-18y",
        5: "L 6-Yard Box Top-Goal",
        6: "L 6-Yard Box Top-Outer",
        7: "L 6-Yard Box Bot-Goal",
        8: "L 6-Yard Box Bot-Outer",
        9: "Bottom-Left Corner",
        10: "L Penalty Arc Apex",
        11: "Halfway Top Touchline",
        12: "Halfway Bot Touchline",
        13: "Center Circle Top",
        14: "Center Circle Bottom",
        15: "Center Spot",
        16: "Top-Right Corner",
        17: "R Penalty Box Top-Goal",
        18: "R Penalty Box Top-18y",
        19: "R Penalty Box Bot-Goal",
        20: "R Penalty Box Bot-18y",
        21: "R 6-Yard Box Top-Goal",
        22: "R 6-Yard Box Top-Outer",
        23: "R 6-Yard Box Bot-Goal",
        24: "R 6-Yard Box Bot-Outer",
        25: "Bottom-Right Corner",
        26: "R Penalty Arc Apex",
        27: "Center Circle Left",
        28: "Center Circle Right",
    }
    items = []
    for idx, (px, py) in coords.items():
        items.append(
            {
                "id": KEYPOINT_NAMES[idx],
                "index": idx,
                "label": labels.get(idx, KEYPOINT_NAMES[idx]),
                "pitch_x": round(px, 2),
                "pitch_y": round(py, 2),
            }
        )
    # Add penalty spots explicitly (super easy to click on real footage!)
    items.append({"id": "l_penalty_spot", "index": 29, "label": "L Penalty Spot", "pitch_x": 11.0, "pitch_y": round(pitch_width / 2.0, 2)})
    items.append({"id": "r_penalty_spot", "index": 30, "label": "R Penalty Spot", "pitch_x": round(pitch_length - 11.0, 2), "pitch_y": round(pitch_width / 2.0, 2)})
    return items


class HomographyEstimator:
    """Estimates, validates, propagates, and temporally smooths camera-to-pitch homography."""

    def __init__(self, config: Optional[PitchConfig] = None):
        self.config = config or PitchConfig()
        self.current_homography: Optional[np.ndarray] = None
        self.history: Deque[np.ndarray] = deque(maxlen=self.config.homography_smoothing_window)
        self.last_confidence: float = 0.0
        self.last_reprojection_error_m: float = 0.0
        self.last_inliers: int = 0
        self.source: str = "none"  # 'auto_keypoints' | 'manual' | 'propagated' | 'synthetic'

    def reset(self) -> None:
        self.current_homography = None
        self.history.clear()
        self.last_confidence = 0.0
        self.last_reprojection_error_m = 0.0
        self.last_inliers = 0
        self.source = "none"

    def compute_from_points(
        self,
        image_points: np.ndarray,
        pitch_points: np.ndarray,
        source: str = "manual",
        smooth: bool = True,
        ransac_thresh_m: float = 2.5,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Compute camera-to-pitch homography from >=4 point correspondences."""
        if len(image_points) < 4 or len(pitch_points) < 4:
            logger.warning("At least 4 correspondence points required (got %d)", len(image_points))
            return None, 0.0

        img_pts = np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)
        pit_pts = np.asarray(pitch_points, dtype=np.float32).reshape(-1, 1, 2)

        # Reject collinear inputs early
        if not self._has_non_degenerate_spread(img_pts.reshape(-1, 2)) or not self._has_non_degenerate_spread(pit_pts.reshape(-1, 2)):
            logger.warning("Correspondence points are collinear or degenerate.")
            return None, 0.0

        method = cv2.RANSAC if len(img_pts) > 4 else 0
        h_matrix, mask = cv2.findHomography(img_pts, pit_pts, method, ransac_thresh_m)
        if h_matrix is None:
            logger.warning("Homography computation failed.")
            return None, 0.0

        inliers = int(np.sum(mask)) if mask is not None else len(img_pts)
        confidence, mean_err = self._evaluate_homography(h_matrix, img_pts, pit_pts, mask)
        if confidence < 0.35:
            logger.warning(
                "Computed homography failed sanity checks (conf=%.2f, err=%.2fm)", confidence, mean_err
            )
            return None, confidence

        # Refine with DLT least squares on RANSAC inliers for lower jitter
        if mask is not None and inliers >= 4 and len(img_pts) > 4:
            inl = mask.ravel().astype(bool)
            if int(np.sum(inl)) >= 4:
                h_ref, _ = cv2.findHomography(img_pts[inl], pit_pts[inl], 0)
                if h_ref is not None:
                    c_ref, e_ref = self._evaluate_homography(h_ref, img_pts[inl], pit_pts[inl], None)
                    if c_ref >= confidence - 0.05:
                        h_matrix, confidence, mean_err = h_ref, c_ref, e_ref

        result_h = self._smooth_homography(h_matrix) if smooth else self._normalize(h_matrix)
        self.current_homography = result_h
        self.last_confidence = confidence
        self.last_reprojection_error_m = mean_err
        self.last_inliers = inliers
        self.source = source
        return result_h, confidence

    def update_propagated(
        self,
        new_h: np.ndarray,
        decay: float = 0.96,
        min_keep: float = 0.25,
    ) -> bool:
        """Accept a motion-propagated homography if geometrically healthy."""
        if new_h is None or new_h.shape != (3, 3) or np.any(np.isnan(new_h)) or np.any(np.isinf(new_h)):
            return False
        det = float(np.linalg.det(new_h))
        if abs(det) < 1e-12:
            return False
        norm_h = self._normalize(new_h)
        # Ensure propagated matrix stays well conditioned
        _, s, _ = np.linalg.svd(norm_h)
        cond = s[0] / max(s[-1], 1e-12)
        if cond > 1e7:
            return False

        self.current_homography = norm_h
        self.last_confidence = max(min_keep, self.last_confidence * decay)
        if self.source != "manual":
            self.source = "propagated"
        return True

    def validate_homography(
        self,
        h_matrix: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
    ) -> float:
        """Backward-compatible wrapper returning confidence score in [0.0, 1.0]."""
        conf, _ = self._evaluate_homography(h_matrix, src_pts, dst_pts, None)
        return conf

    def _evaluate_homography(
        self,
        h_matrix: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        if h_matrix.shape != (3, 3) or np.any(np.isnan(h_matrix)) or np.any(np.isinf(h_matrix)):
            return 0.0, 999.0

        det = float(np.linalg.det(h_matrix))
        if abs(det) < 1e-12:
            return 0.0, 999.0

        src_2d = src_pts.reshape(-1, 2)
        dst_2d = dst_pts.reshape(-1, 2)

        # Inlier subset for error measurement
        if mask is not None and int(np.sum(mask)) >= 4:
            inl = mask.ravel().astype(bool)
            s_eval, d_eval = src_pts[inl], dst_pts[inl]
            inlier_ratio = float(np.sum(inl) / len(mask))
        else:
            s_eval, d_eval = src_pts, dst_pts
            inlier_ratio = 1.0

        projected = cv2.perspectiveTransform(s_eval, h_matrix)
        errors = np.linalg.norm(projected - d_eval, axis=2).ravel()
        mean_error_m = float(np.mean(errors))
        if mean_error_m > 4.5 or not np.isfinite(mean_error_m):
            return 0.1, mean_error_m

        # Orientation / twist sanity: verify Jacobian determinant has consistent sign at sample points
        s_hom = np.hstack([s_eval.reshape(-1, 2), np.ones((len(s_eval), 1))]) @ h_matrix.T
        if np.any(s_hom[:, 2] <= 1e-4) and np.any(s_hom[:, 2] >= -1e-4):
            # Mixed signs across infinity indicate a folded/invalid horizon crossing
            if not (np.all(s_hom[:, 2] > 0) or np.all(s_hom[:, 2] < 0)):
                return 0.1, mean_error_m

        # Verify convex area preservation when >= 4 points form a polygon
        if len(src_2d) == 4:
            hull_src = cv2.convexHull(src_2d.astype(np.float32))
            hull_dst = cv2.convexHull(dst_2d.astype(np.float32))
            if len(hull_src) < 4 or len(hull_dst) < 4:
                return 0.15, mean_error_m
            # Also check cyclic orientation (cross products preserve sign unless mirrored/bowtied)
            if self._is_bowtie_quad(src_2d) or self._is_bowtie_quad(dst_2d):
                return 0.1, mean_error_m

        error_score = max(0.0, 1.0 - (mean_error_m / 3.0))
        _, s, _ = np.linalg.svd(self._normalize(h_matrix))
        cond = s[0] / max(s[-1], 1e-9)
        cond_score = 1.0 if cond < 1e5 else max(0.0, 1.0 - np.log10(cond) / 10.0)
        count_bonus = min(1.0, len(s_eval) / 6.0)

        confidence = 0.55 * error_score + 0.20 * cond_score + 0.15 * inlier_ratio + 0.10 * count_bonus
        return float(np.clip(confidence, 0.0, 1.0)), mean_error_m

    @staticmethod
    def _has_non_degenerate_spread(pts: np.ndarray) -> bool:
        if len(pts) < 4:
            return False
        centered = pts - pts.mean(axis=0)
        _, sv, _ = np.linalg.svd(centered, full_matrices=False)
        if len(sv) < 2 or sv[0] < 1e-6:
            return False
        return (sv[1] / sv[0]) > 0.015

    @staticmethod
    def _is_bowtie_quad(quad: np.ndarray) -> bool:
        signs = []
        for i in range(4):
            a = quad[i]
            b = quad[(i + 1) % 4]
            c = quad[(i + 2) % 4]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) > 1e-6:
                signs.append(cross > 0)
        return len(set(signs)) > 1

    @staticmethod
    def _normalize(h: np.ndarray) -> np.ndarray:
        h64 = h.astype(np.float64)
        denom = h64[2, 2] if abs(h64[2, 2]) > 1e-12 else 1.0
        return (h64 / denom).astype(np.float32)

    def _smooth_homography(self, new_h: np.ndarray) -> np.ndarray:
        """Exponential weighted temporal smoothing over recent homographies."""
        norm_h = self._normalize(new_h).astype(np.float64)
        # If new homography jumps wildly (e.g. post-cut), clear buffer instead of blending garbage
        if self.history:
            prev = self.history[-1]
            diff = np.linalg.norm(norm_h[:2, :] - prev[:2, :]) / max(1.0, np.linalg.norm(prev[:2, :]))
            if diff > 0.35:
                self.history.clear()
        self.history.append(norm_h)

        if len(self.history) == 1:
            return norm_h.astype(np.float32)

        weights = [1.5 ** i for i in range(len(self.history))]
        total_w = sum(weights)
        smoothed = np.zeros((3, 3), dtype=np.float64)
        for w, h in zip(weights, self.history):
            smoothed += (w / total_w) * h
        return self._normalize(smoothed)

    def frame_to_pitch(self, points: np.ndarray) -> np.ndarray:
        """Transform image coordinates (px) to pitch metric plane (m)."""
        if self.current_homography is None:
            raise ValueError("Homography has not been calibrated or computed.")
        pts = np.asarray(points, dtype=np.float32)
        single = pts.ndim == 1
        pts_3 = pts.reshape(1, 1, 2) if single else pts.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts_3, self.current_homography.astype(np.float64))
        res = transformed.reshape(-1, 2)
        return res[0] if single else res

    def pitch_to_frame(self, points: np.ndarray) -> np.ndarray:
        """Transform pitch coordinates (m) to image perspective pixels (px)."""
        if self.current_homography is None:
            raise ValueError("Homography has not been calibrated or computed.")
        h_inv = np.linalg.inv(self.current_homography.astype(np.float64))
        pts = np.asarray(points, dtype=np.float32)
        single = pts.ndim == 1
        pts_3 = pts.reshape(1, 1, 2) if single else pts.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts_3, h_inv)
        res = transformed.reshape(-1, 2)
        return res[0] if single else res

    def project_pitch_segment_to_frame(
        self,
        p1_pitch: Tuple[float, float],
        p2_pitch: Tuple[float, float],
        frame_shape: Tuple[int, int],
        samples: int = 40,
    ) -> List[Tuple[int, int]]:
        """Safely project a pitch-plane line segment, clipping points behind the camera plane."""
        if self.current_homography is None:
            return []
        try:
            h_inv = np.linalg.inv(self.current_homography.astype(np.float64))
        except np.linalg.LinAlgError:
            return []

        xs = np.linspace(p1_pitch[0], p2_pitch[0], samples)
        ys = np.linspace(p1_pitch[1], p2_pitch[1], samples)
        hom = np.stack([xs, ys, np.ones(samples)], axis=1) @ h_inv.T

        h, w = frame_shape[:2]
        pad = max(w, h) * 2
        pts_out: List[Tuple[int, int]] = []
        for xh, yh, wh in hom:
            if wh <= 1e-4:
                continue
            u, v = xh / wh, yh / wh
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            if -pad <= u <= w + pad and -pad <= v <= h + pad:
                pts_out.append((int(round(u)), int(round(v))))
        return pts_out

    def estimate_pixel_error_in_meters(self, image_pt: Tuple[float, float], px_err: float = 3.0) -> float:
        """Convert a pixel localization uncertainty at image_pt into meters along the pitch X axis."""
        if self.current_homography is None:
            return 0.15
        try:
            p0 = self.frame_to_pitch(np.array([image_pt[0], image_pt[1]], dtype=np.float32))
            px = self.frame_to_pitch(np.array([image_pt[0] + px_err, image_pt[1]], dtype=np.float32))
            py = self.frame_to_pitch(np.array([image_pt[0], image_pt[1] + px_err], dtype=np.float32))
            err = max(abs(float(px[0] - p0[0])), abs(float(py[0] - p0[0])))
            return float(np.clip(err, 0.02, 2.5))
        except Exception:
            return 0.15

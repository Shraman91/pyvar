"""Camera Motion Compensation (CMC) and scene-cut detection for broadcast football.

Tracks static background pitch features (grass stripes, lines, stadium edge)
while masking out moving player bounding boxes. Produces frame-to-frame
homography/affine motion transforms used to:
  1. Propagate pitch calibration across panning/tilting/zooming cameras.
  2. Compensate player/ball tracking across fast broadcast pans.
  3. Detect broadcast camera cuts / replay switches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np


@dataclass
class MotionEstimate:
    """Estimated rigid/projective camera motion between frame t-1 and frame t."""

    matrix: np.ndarray  # 3x3 homography mapping prev_px -> curr_px
    inlier_count: int
    inlier_ratio: float
    is_scene_cut: bool
    translation_px: Tuple[float, float]
    scale_factor: float
    valid: bool


class CameraMotionEstimator:
    """Estimates broadcast pan/tilt/zoom motion via KLT optical flow + ORB fallback."""

    def __init__(
        self,
        max_features: int = 400,
        downscale: float = 0.5,
        scene_cut_threshold: float = 0.42,
    ):
        self.max_features = max(60, int(max_features))
        self.downscale = float(np.clip(downscale, 0.25, 1.0))
        self.scene_cut_threshold = float(scene_cut_threshold)

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._orb = cv2.ORB_create(nfeatures=self.max_features * 2)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def reset(self) -> None:
        """Clear previous frame state (call when starting a new video or after seek)."""
        self._prev_gray = None
        self._prev_hist = None

    def _compute_hist(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _build_static_mask(
        self,
        gray_shape: Tuple[int, int],
        exclude_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> np.ndarray:
        h, w = gray_shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        # Exclude extreme top scoreboard / bottom ticker margins slightly
        # (keep pitch center, penalty areas, and touchlines active)
        margin_y = int(round(h * 0.03))
        if margin_y > 0:
            mask[:margin_y, :] = 0
        if exclude_boxes:
            s = self.downscale
            for x1, y1, x2, y2 in exclude_boxes:
                pad = 6
                ix1 = max(0, int(np.floor(x1 * s)) - pad)
                iy1 = max(0, int(np.floor(y1 * s)) - pad)
                ix2 = min(w, int(np.ceil(x2 * s)) + pad)
                iy2 = min(h, int(np.ceil(y2 * s)) + pad)
                if ix2 > ix1 and iy2 > iy1:
                    mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def _to_full_res_homography(self, h_scaled: np.ndarray) -> np.ndarray:
        s = self.downscale
        if abs(s - 1.0) < 1e-6:
            return h_scaled.astype(np.float64)
        scale_down = np.diag([s, s, 1.0])
        scale_up = np.diag([1.0 / s, 1.0 / s, 1.0])
        h_full = scale_up @ h_scaled @ scale_down
        if abs(h_full[2, 2]) > 1e-12:
            h_full /= h_full[2, 2]
        return h_full.astype(np.float64)

    def _detect_scene_cut_hist(self, bgr: np.ndarray) -> bool:
        hist = self._compute_hist(bgr)
        is_cut = False
        if self._prev_hist is not None:
            dist = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if dist >= self.scene_cut_threshold:
                is_cut = True
        self._prev_hist = hist
        return is_cut

    def estimate(
        self,
        frame_bgr: np.ndarray,
        exclude_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> MotionEstimate:
        """Compute camera motion matrix mapping previous frame pixels -> current frame pixels."""
        is_hist_cut = self._detect_scene_cut_hist(frame_bgr)

        if self.downscale < 0.999:
            small = cv2.resize(
                frame_bgr,
                (0, 0),
                fx=self.downscale,
                fy=self.downscale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        identity = np.eye(3, dtype=np.float64)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape or is_hist_cut:
            self._prev_gray = gray
            return MotionEstimate(
                matrix=identity,
                inlier_count=0,
                inlier_ratio=0.0,
                is_scene_cut=is_hist_cut,
                translation_px=(0.0, 0.0),
                scale_factor=1.0,
                valid=False,
            )

        mask = self._build_static_mask(gray.shape, exclude_boxes)
        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_features,
            qualityLevel=0.015,
            minDistance=10,
            blockSize=5,
            mask=mask,
        )

        src_pts: Optional[np.ndarray] = None
        dst_pts: Optional[np.ndarray] = None

        if prev_pts is not None and len(prev_pts) >= 12:
            curr_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                prev_pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            # Forward-backward check removes drifting/occluded tracks
            back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                gray,
                self._prev_gray,
                curr_pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            fb_err = np.linalg.norm(prev_pts - back_pts, axis=2).ravel()
            good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5)
            if int(np.sum(good)) >= 10:
                src_pts = prev_pts[good].reshape(-1, 2)
                dst_pts = curr_pts[good].reshape(-1, 2)

        # Fallback to ORB matching on very fast pans where LK loses lock
        if src_pts is None or len(src_pts) < 10:
            kp1, des1 = self._orb.detectAndCompute(self._prev_gray, mask)
            kp2, des2 = self._orb.detectAndCompute(gray, mask)
            if des1 is not None and des2 is not None and len(des1) >= 10 and len(des2) >= 10:
                matches = self._bf.match(des1, des2)
                matches = sorted(matches, key=lambda m: m.distance)[:150]
                if len(matches) >= 10:
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches])
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches])

        self._prev_gray = gray

        if src_pts is None or dst_pts is None or len(src_pts) < 8:
            return MotionEstimate(
                matrix=identity,
                inlier_count=0,
                inlier_ratio=0.0,
                is_scene_cut=True,
                translation_px=(0.0, 0.0),
                scale_factor=1.0,
                valid=False,
            )

        # Prefer homography (captures slight broadcast tilt/zoom pan accurately),
        # with partial affine fallback if homography is badly conditioned.
        h_scaled, inliers = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=2.5, confidence=0.99
        )
        if h_scaled is None or inliers is None:
            m_aff, inliers = cv2.estimateAffinePartial2D(
                src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=2.5
            )
            if m_aff is None or inliers is None:
                return MotionEstimate(
                    matrix=identity,
                    inlier_count=0,
                    inlier_ratio=0.0,
                    is_scene_cut=False,
                    translation_px=(0.0, 0.0),
                    scale_factor=1.0,
                    valid=False,
                )
            h_scaled = np.eye(3, dtype=np.float64)
            h_scaled[:2, :] = m_aff

        inlier_count = int(np.sum(inliers))
        inlier_ratio = float(inlier_count / max(1, len(src_pts)))
        h_full = self._to_full_res_homography(h_scaled)

        # Sanity checks on motion magnitude (prevent wild projective drift)
        det2 = float(np.linalg.det(h_full[:2, :2]))
        scale_est = float(np.sqrt(abs(det2))) if det2 > 0 else 0.0
        tx, ty = float(h_full[0, 2]), float(h_full[1, 2])
        is_sane = (
            inlier_count >= 8
            and inlier_ratio >= 0.25
            and 0.80 <= scale_est <= 1.25
            and abs(tx) < frame_bgr.shape[1] * 0.35
            and abs(ty) < frame_bgr.shape[0] * 0.35
            and abs(h_full[2, 0]) < 1e-3
            and abs(h_full[2, 1]) < 1e-3
        )
        if not is_sane:
            return MotionEstimate(
                matrix=identity,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                is_scene_cut=inlier_ratio < 0.15,
                translation_px=(tx, ty),
                scale_factor=scale_est,
                valid=False,
            )

        return MotionEstimate(
            matrix=h_full,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            is_scene_cut=False,
            translation_px=(tx, ty),
            scale_factor=scale_est,
            valid=True,
        )


def propagate_homography(
    prev_img_to_pitch: np.ndarray,
    motion_prev_to_curr: np.ndarray,
) -> Optional[np.ndarray]:
    """Propagate image->pitch homography using frame-to-frame camera motion.

    Given:
        pitch = H_{t-1} * p_{t-1}
        p_t   = M_{t-1 -> t} * p_{t-1}   =>   p_{t-1} = inv(M) * p_t
    Therefore:
        H_t = H_{t-1} * inv(M_{t-1 -> t})
    """
    try:
        m_inv = np.linalg.inv(motion_prev_to_curr)
    except np.linalg.LinAlgError:
        return None
    h_curr = prev_img_to_pitch.astype(np.float64) @ m_inv
    if np.any(np.isnan(h_curr)) or np.any(np.isinf(h_curr)):
        return None
    if abs(h_curr[2, 2]) > 1e-12:
        h_curr /= h_curr[2, 2]
    return h_curr

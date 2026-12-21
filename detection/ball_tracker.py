"""2D constant-acceleration Kalman tracker for the football.

Addresses the hardest failure mode in single-camera VAR: the small, fast,
motion-blurred ball vanishing behind players or producing false positives
on white socks, penalty spots, or advertising boards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np

from .detector import DetectedObject


@dataclass
class BallState:
    """Tracked ball position for a single video frame."""

    frame_index: int
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    confidence: float
    interpolated: bool = False
    bbox: Optional[Tuple[float, float, float, float]] = None


class BallKalmanTracker:
    """Tracks the football with multi-hypothesis gating and gap interpolation."""

    def __init__(
        self,
        max_gap_frames: int = 12,
        max_jump_px: float = 160.0,
        process_noise: float = 3.5,
        measurement_noise: float = 4.0,
    ):
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.max_jump_px = float(max_jump_px)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)

        # State vector: [x, y, vx, vy]^T (constant velocity with generous Q for kicks)
        self._x: Optional[np.ndarray] = None
        self._p: Optional[np.ndarray] = None
        self._last_obs_frame: int = -999
        self._last_frame: int = -999
        self._missed: int = 0
        self._last_size: Tuple[float, float] = (12.0, 12.0)

        self.history: List[BallState] = []

    def reset(self) -> None:
        self._x = None
        self._p = None
        self._last_obs_frame = -999
        self._last_frame = -999
        self._missed = 0
        self.history.clear()

    def apply_camera_motion(self, motion_prev_to_curr: np.ndarray) -> None:
        """Warp Kalman predicted ball position across broadcast camera pan."""
        if self._x is None:
            return
        pt = np.array([self._x[0], self._x[1], 1.0], dtype=np.float64)
        warped = motion_prev_to_curr @ pt
        if abs(warped[2]) > 1e-9:
            self._x[0] = warped[0] / warped[2]
            self._x[1] = warped[1] / warped[2]

    def _predict(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        f = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.92, 0.0],  # mild drag keeps missed tracks from flying off-screen
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=np.float64,
        )
        q_pos = (self.process_noise ** 2) * max(1.0, dt)
        q_vel = (self.process_noise ** 2) * 2.5 * max(1.0, dt)
        q = np.diag([q_pos, q_pos, q_vel, q_vel])
        x_pred = f @ self._x
        p_pred = f @ self._p @ f.T + q
        return x_pred, p_pred

    def _init_state(self, cx: float, cy: float, frame_index: int, box: Tuple[float, float, float, float]) -> None:
        self._x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self._p = np.diag([25.0, 25.0, 120.0, 120.0])
        self._last_obs_frame = frame_index
        self._last_frame = frame_index
        self._missed = 0
        self._last_size = (max(6.0, box[2] - box[0]), max(6.0, box[3] - box[1]))

    def update(
        self,
        frame_index: int,
        candidates: Sequence[DetectedObject],
        primary: Optional[DetectedObject] = None,
    ) -> Optional[DetectedObject]:
        """Select the best ball detection and update the Kalman state.

        Returns either the accepted detection or a predicted/interpolated
        DetectedObject (marked `label='ball_pred'`) during short occlusions.
        """
        pool: List[DetectedObject] = list(candidates)
        if primary is not None and primary not in pool:
            pool.append(primary)

        if self._x is None:
            if not pool:
                return None
            best = max(pool, key=lambda o: o.confidence)
            cx, cy = best.center
            self._init_state(cx, cy, frame_index, best.bbox)
            self.history.append(
                BallState(frame_index, (cx, cy), (0.0, 0.0), best.confidence, False, best.bbox)
            )
            return best

        dt = max(1.0, float(frame_index - self._last_frame))
        self._last_frame = frame_index
        x_pred, p_pred = self._predict(dt)
        pred_pt = np.array([x_pred[0], x_pred[1]])

        # Adaptive gate grows slightly when frames were missed
        gate = self.max_jump_px * (1.0 + 0.25 * min(self._missed, 5))

        # Score candidate detections by distance to prediction & confidence
        chosen: Optional[DetectedObject] = None
        best_score = float("inf")
        for cand in pool:
            cx, cy = cand.center
            dist = float(np.hypot(cx - pred_pt[0], cy - pred_pt[1]))
            if dist > gate:
                continue
            # Lower score is better; high confidence lowers effective distance
            score = dist - cand.confidence * 55.0
            if score < best_score:
                best_score = score
                chosen = cand

        if chosen is not None:
            z = np.array([chosen.center[0], chosen.center[1]], dtype=np.float64)
            h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
            r = np.eye(2, dtype=np.float64) * (self.measurement_noise ** 2)
            s = h_mat @ p_pred @ h_mat.T + r
            k = p_pred @ h_mat.T @ np.linalg.inv(s)
            self._x = x_pred + k @ (z - h_mat @ x_pred)
            self._p = (np.eye(4) - k @ h_mat) @ p_pred
            self._last_obs_frame = frame_index
            self._missed = 0
            self._last_size = (max(6.0, chosen.width), max(6.0, chosen.height))
            state = BallState(
                frame_index=frame_index,
                position=(float(chosen.center[0]), float(chosen.center[1])),
                velocity=(float(self._x[2]), float(self._x[3])),
                confidence=float(chosen.confidence),
                interpolated=False,
                bbox=chosen.bbox,
            )
            self.history.append(state)
            return chosen

        # No valid in-gate detection
        self._missed += 1
        if pool and self._missed >= self.max_gap_frames:
            # Track lost for too long — re-acquire highest-confidence ball
            best = max(pool, key=lambda o: o.confidence)
            cx, cy = best.center
            self._init_state(cx, cy, frame_index, best.bbox)
            self.history.append(
                BallState(frame_index, (cx, cy), (0.0, 0.0), best.confidence, False, best.bbox)
            )
            return best

        if self._missed <= self.max_gap_frames:
            self._x = x_pred
            self._p = p_pred
            bw, bh = self._last_size
            cx, cy = float(x_pred[0]), float(x_pred[1])
            pred_box = (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)
            conf = max(0.05, 0.45 * (0.85 ** self._missed))
            pred_obj = DetectedObject(
                bbox=pred_box,
                confidence=conf,
                class_id=32,
                label="ball",
                interpolated=True,
            )
            self.history.append(
                BallState(
                    frame_index=frame_index,
                    position=(cx, cy),
                    velocity=(float(self._x[2]), float(self._x[3])),
                    confidence=conf,
                    interpolated=True,
                    bbox=pred_box,
                )
            )
            return pred_obj

        # Expired track
        self._x = None
        self._p = None
        return None


def interpolate_ball_gaps(states: List[BallState], max_gap: int = 10) -> List[BallState]:
    """Post-pass linear interpolation replacing short missing/predicted gaps between real detections."""
    if len(states) < 3:
        return states
    out = list(states)
    obs_indices = [i for i, st in enumerate(out) if not st.interpolated]
    for a, b in zip(obs_indices, obs_indices[1:]):
        gap = b - a
        if 1 < gap <= max_gap:
            p0 = out[a].position
            p1 = out[b].position
            f0 = out[a].frame_index
            f1 = out[b].frame_index
            span = max(1, f1 - f0)
            vx = (p1[0] - p0[0]) / span
            vy = (p1[1] - p0[1]) / span
            for k in range(a + 1, b):
                t = (out[k].frame_index - f0) / span
                nx = p0[0] + t * (p1[0] - p0[0])
                ny = p0[1] + t * (p1[1] - p0[1])
                bw, bh = (12.0, 12.0)
                if out[a].bbox:
                    bw = out[a].bbox[2] - out[a].bbox[0]
                    bh = out[a].bbox[3] - out[a].bbox[1]
                out[k] = BallState(
                    frame_index=out[k].frame_index,
                    position=(nx, ny),
                    velocity=(vx, vy),
                    confidence=0.35,
                    interpolated=True,
                    bbox=(nx - bw / 2.0, ny - bh / 2.0, nx + bw / 2.0, ny + bh / 2.0),
                )
    return out

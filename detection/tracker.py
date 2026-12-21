"""Multi-object player tracking module using ByteTrack + Camera Motion Compensation.

Assigns persistent tracking IDs across panning broadcast frames, preserves entity
roles (player / goalkeeper / referee) via temporal voting, and records both
image-space and metric pitch-space trajectories.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple
import logging
import warnings
import numpy as np

from config import TrackingConfig
from .ball_tracker import BallKalmanTracker
from .cmc import CameraMotionEstimator, MotionEstimate
from .detector import DetectedObject, FrameDetections

logger = logging.getLogger("pyvar.tracker")


class PlayerTracker:
    """ByteTrack wrapper with Camera Motion Compensation and Ball Kalman tracking."""

    def __init__(self, config: Optional[TrackingConfig] = None):
        self.config = config or TrackingConfig()
        self._tracker = None
        self._initialized = False

        self.track_histories: Dict[int, Deque[Tuple[int, Tuple[float, float]]]] = {}
        self.pitch_histories: Dict[int, Deque[Tuple[int, Tuple[float, float]]]] = {}
        self.role_votes: Dict[int, Deque[str]] = {}
        self.ball_history: Deque[Tuple[int, Tuple[float, float]]] = deque(
            maxlen=self.config.track_history_len
        )
        self.ball_pitch_history: Deque[Tuple[int, Tuple[float, float]]] = deque(
            maxlen=self.config.track_history_len
        )
        self.cmc = CameraMotionEstimator(
            max_features=self.config.cmc_max_features,
            downscale=self.config.cmc_downscale,
        )
        self.ball_tracker = BallKalmanTracker(
            max_gap_frames=self.config.ball_max_gap_frames,
            max_jump_px=self.config.ball_max_jump_px,
            process_noise=self.config.ball_process_noise,
            measurement_noise=self.config.ball_measurement_noise,
        )
        self.last_motion: Optional[MotionEstimate] = None

    def _ensure_tracker(self) -> None:
        if self._initialized:
            return
        import supervision as sv

        logger.info("Initializing ByteTrack tracker...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self._tracker = sv.ByteTrack(
                track_activation_threshold=self.config.track_activation_threshold,
                lost_track_buffer=self.config.lost_track_buffer,
                minimum_matching_threshold=self.config.minimum_matching_threshold,
                frame_rate=self.config.frame_rate,
            )
        self._initialized = True

    def reset(self) -> None:
        """Reset all tracks (e.g. on broadcast scene cut or replay switch)."""
        if self._tracker is not None and hasattr(self._tracker, "reset"):
            self._tracker.reset()
        self.track_histories.clear()
        self.pitch_histories.clear()
        self.role_votes.clear()
        self.ball_history.clear()
        self.ball_pitch_history.clear()
        self.cmc.reset()
        self.ball_tracker.reset()
        self.last_motion = None

    @property
    def last_ball_hint(self) -> Optional[Tuple[float, float]]:
        """Last tracked ball position in pixel coordinates for ROI search."""
        if not self.ball_tracker.history:
            return None
        return self.ball_tracker.history[-1].position

    def update(
        self,
        frame_detections: FrameDetections,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> FrameDetections:
        """Update player tracks (and optionally CMC + Ball Kalman) for the current frame."""
        self._ensure_tracker()
        import supervision as sv

        people = frame_detections.all_people
        exclude_boxes = [p.bbox for p in people]

        # 1. Estimate camera motion when full frame is provided
        motion: Optional[MotionEstimate] = None
        if self.config.enable_cmc and frame_bgr is not None:
            motion = self.cmc.estimate(frame_bgr, exclude_boxes=exclude_boxes)
            self.last_motion = motion
            if motion.is_scene_cut:
                logger.info("Scene cut detected at frame %d — resetting tracker", frame_detections.frame_index)
                if self._tracker is not None and hasattr(self._tracker, "reset"):
                    self._tracker.reset()
                self.track_histories.clear()
                self.role_votes.clear()
                self.ball_tracker.reset()
            elif motion.valid:
                self._warp_histories(motion.matrix)
                self.ball_tracker.apply_camera_motion(motion.matrix)

        # 2. Update ByteTrack across all human entities (players, GKs, referees)
        if not people:
            self._tracker.update_with_detections(sv.Detections.empty())
        else:
            xyxy = np.array([p.bbox for p in people], dtype=np.float32)
            confidence = np.array([p.confidence for p in people], dtype=np.float32)
            # Track all people under one ID space so a player/GK flicker keeps the same ID
            unified_class = np.zeros(len(people), dtype=int)
            sv_detections = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=unified_class)

            tracked = self._tracker.update_with_detections(sv_detections)
            tracked_xyxy = tracked.xyxy if len(tracked) > 0 else np.empty((0, 4))
            tracker_ids = (
                tracked.tracker_id
                if (len(tracked) > 0 and tracked.tracker_id is not None)
                else []
            )

            if len(tracked_xyxy) > 0:
                used_track_indices = set()
                # Match by highest IoU, enforcing one-to-one assignment
                pairs: List[Tuple[float, int, int]] = []
                for p_idx, person in enumerate(people):
                    p_box = np.array(person.bbox, dtype=np.float32)
                    for t_idx, t_box in enumerate(tracked_xyxy):
                        iou = self._calculate_iou(p_box, t_box)
                        if iou > 0.30:
                            pairs.append((iou, p_idx, t_idx))
                pairs.sort(reverse=True)
                assigned_people = set()

                for _, p_idx, t_idx in pairs:
                    if p_idx in assigned_people or t_idx in used_track_indices:
                        continue
                    assigned_people.add(p_idx)
                    used_track_indices.add(t_idx)
                    person = people[p_idx]
                    best_id = int(tracker_ids[t_idx])
                    person.track_id = best_id

                    # Temporal majority vote stabilizes player/goalkeeper/referee class flicker
                    if person.role:
                        votes = self.role_votes.setdefault(best_id, deque(maxlen=20))
                        votes.append(person.role)
                        voted_role = Counter(votes).most_common(1)[0][0]
                        person.role = voted_role
                        if voted_role == "referee":
                            person.team_id = "referee"
                            person.label = "referee"
                        elif voted_role == "goalkeeper":
                            person.team_id = "goalkeeper"
                            person.label = "goalkeeper"

                    hist = self.track_histories.setdefault(
                        best_id, deque(maxlen=self.config.track_history_len)
                    )
                    hist.append((frame_detections.frame_index, person.bottom_center))

        # 3. Ball Kalman tracking (gates false positives & fills brief occlusions)
        tracked_ball = self.ball_tracker.update(
            frame_index=frame_detections.frame_index,
            candidates=frame_detections.ball_candidates,
            primary=frame_detections.ball,
        )
        frame_detections.ball = tracked_ball
        if tracked_ball is not None:
            self.ball_history.append((frame_detections.frame_index, tracked_ball.center))

        return frame_detections

    def _warp_histories(self, motion_matrix: np.ndarray) -> None:
        """Transform stored image-space trails so trails stick to the grass during camera pan."""
        for track_id, hist in self.track_histories.items():
            if not hist:
                continue
            pts = np.array([pt for _, pt in hist], dtype=np.float32).reshape(-1, 1, 2)
            warped = cv2_transform_safe(pts, motion_matrix)
            if warped is not None:
                self.track_histories[track_id] = deque(
                    [(f_idx, (float(w[0]), float(w[1]))) for (f_idx, _), w in zip(hist, warped)],
                    maxlen=self.config.track_history_len,
                )
        if self.ball_history:
            pts = np.array([pt for _, pt in self.ball_history], dtype=np.float32).reshape(-1, 1, 2)
            warped = cv2_transform_safe(pts, motion_matrix)
            if warped is not None:
                self.ball_history = deque(
                    [
                        (f_idx, (float(w[0]), float(w[1])))
                        for (f_idx, _), w in zip(self.ball_history, warped)
                    ],
                    maxlen=self.config.track_history_len,
                )

    def record_pitch_positions(
        self,
        frame_index: int,
        player_pitch_map: Dict[int, Tuple[float, float]],
        ball_pitch: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Store metric pitch-space positions for smooth trails & speed calculation."""
        for tid, pos in player_pitch_map.items():
            hist = self.pitch_histories.setdefault(tid, deque(maxlen=self.config.track_history_len))
            hist.append((frame_index, pos))
        if ball_pitch is not None:
            self.ball_pitch_history.append((frame_index, ball_pitch))

    def get_trajectory(self, track_id: int) -> List[Tuple[float, float]]:
        if track_id not in self.track_histories:
            return []
        return [pt for _, pt in self.track_histories[track_id]]

    def get_ball_trajectory(self) -> List[Tuple[float, float]]:
        return [pt for _, pt in self.ball_history]

    def estimate_player_speed_mps(self, track_id: int, fps: float) -> float:
        """Estimate instantaneous speed (m/s) from recent pitch history."""
        hist = self.pitch_histories.get(track_id)
        if not hist or len(hist) < 2 or fps <= 0:
            return 0.0
        f0, p0 = hist[-min(len(hist), 5)]
        f1, p1 = hist[-1]
        dt = (f1 - f0) / fps
        if dt <= 1e-4:
            return 0.0
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        return min(12.0, dist / dt)  # clamp to human sprint ceiling

    @staticmethod
    def _calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
        area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
        union = area1 + area2 - intersection
        if union <= 0.0:
            return 0.0
        return float(intersection / union)


def cv2_transform_safe(pts: np.ndarray, h: np.ndarray) -> Optional[np.ndarray]:
    """Perspective-transform points safely without crashing on singular matrices."""
    import cv2

    if h is None or h.shape != (3, 3):
        return None
    try:
        out = cv2.perspectiveTransform(pts, h.astype(np.float64))
        return out.reshape(-1, 2)
    except cv2.error:
        return None

"""Ball pass and kick release detection module for pyvar.

Supports both:
  1. Online frame-by-frame update() (compatible with live/batch pipeline and unit tests).
  2. Offline full-clip detect_candidates() analyzing smoothed metric ball velocity,
     direction change angle, foot proximity, and ball-departure trend to rank the
     most likely pass release frames for the VAR review timeline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import logging
import numpy as np

from config import EventConfig
from detection.detector import DetectedObject, FrameDetections

logger = logging.getLogger("pyvar.pass_detector")


@dataclass
class PassEvent:
    """Represents a detected or manually tagged pass release moment."""

    frame_index: int
    timestamp_ms: float
    passer_id: Optional[int]
    ball_position: Tuple[float, float]
    velocity_before: Tuple[float, float]
    velocity_after: Tuple[float, float]
    accel_magnitude: float
    is_manual: bool = False
    confidence: float = 0.75
    direction_change_deg: float = 0.0
    receiver_id: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": round(self.timestamp_ms, 1),
            "passer_id": self.passer_id,
            "receiver_id": self.receiver_id,
            "ball_position": [round(self.ball_position[0], 1), round(self.ball_position[1], 1)],
            "accel_magnitude": round(self.accel_magnitude, 2),
            "direction_change_deg": round(self.direction_change_deg, 1),
            "confidence": round(self.confidence, 2),
            "is_manual": self.is_manual,
        }


class PassDetector:
    """Detects ball release moments from kinematics and player proximity."""

    def __init__(self, config: Optional[EventConfig] = None):
        self.config = config or EventConfig()
        self.ball_positions: Deque[Tuple[int, Tuple[float, float]]] = deque(maxlen=24)
        self.detected_passes: List[PassEvent] = []
        self.last_pass_frame: int = -999
        self.manual_pass_frame: Optional[int] = None

    def reset(self) -> None:
        self.ball_positions.clear()
        self.detected_passes.clear()
        self.last_pass_frame = -999

    def set_manual_pass_frame(self, frame_index: int, passer_id: Optional[int] = None) -> None:
        self.manual_pass_frame = frame_index
        logger.info("Manual pass moment set at frame %d", frame_index)

    def update(
        self,
        frame_detections: FrameDetections,
        homography: Optional[np.ndarray] = None,
    ) -> Optional[PassEvent]:
        """Process one frame online and return a PassEvent if a kick is triggered."""
        f_idx = frame_detections.frame_index
        ball = frame_detections.ball

        if self.manual_pass_frame is not None and f_idx == self.manual_pass_frame:
            ball_pos = ball.center if ball is not None else (0.0, 0.0)
            closest_p = self._find_closest_player(ball_pos, frame_detections.players)
            event = PassEvent(
                frame_index=f_idx,
                timestamp_ms=frame_detections.timestamp_ms,
                passer_id=closest_p.track_id if closest_p is not None else None,
                ball_position=ball_pos,
                velocity_before=(0.0, 0.0),
                velocity_after=(0.0, 0.0),
                accel_magnitude=10.0,
                is_manual=True,
                confidence=1.0,
            )
            self.detected_passes.append(event)
            return event

        if ball is None:
            return None

        bx, by = ball.center
        self.ball_positions.append((f_idx, (bx, by)))
        if len(self.ball_positions) < 3:
            return None
        if f_idx - self.last_pass_frame < self.config.pass_cooldown_frames:
            return None

        p0 = self.ball_positions[-3][1]
        p1 = self.ball_positions[-2][1]
        p2 = self.ball_positions[-1][1]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        dv = (v2[0] - v1[0], v2[1] - v1[1])
        accel_mag = float(np.hypot(dv[0], dv[1]))
        dir_deg = _angle_between_vectors(v1, v2)

        if accel_mag >= self.config.velocity_change_threshold:
            closest_player = self._find_closest_player((bx, by), frame_detections.players)
            if closest_player is not None:
                dist_px = float(
                    np.hypot(bx - closest_player.bottom_center[0], by - closest_player.bottom_center[1])
                )
                near_player = dist_px <= self.config.ball_proximity_radius_px

                # Also allow metric proximity check if homography is supplied
                if not near_player and homography is not None:
                    bp = _project_pt((bx, by), homography)
                    fp = _project_pt(closest_player.bottom_center, homography)
                    if bp is not None and fp is not None:
                        near_player = float(np.hypot(bp[0] - fp[0], bp[1] - fp[1])) <= self.config.ball_proximity_radius_m

                if near_player:
                    conf = float(np.clip(accel_mag / (self.config.velocity_change_threshold * 3.0), 0.45, 0.95))
                    event = PassEvent(
                        frame_index=f_idx,
                        timestamp_ms=frame_detections.timestamp_ms,
                        passer_id=closest_player.track_id,
                        ball_position=(bx, by),
                        velocity_before=v1,
                        velocity_after=v2,
                        accel_magnitude=accel_mag,
                        is_manual=False,
                        confidence=conf,
                        direction_change_deg=dir_deg,
                    )
                    self.detected_passes.append(event)
                    self.last_pass_frame = f_idx
                    logger.info(
                        "Pass event detected at frame %d by player #%s (accel=%.1f, angle=%.1f°)",
                        f_idx,
                        closest_player.track_id,
                        accel_mag,
                        dir_deg,
                    )
                    return event
        return None

    def detect_candidates_from_history(
        self,
        frame_records: Sequence[dict],
        fps: float = 30.0,
    ) -> List[PassEvent]:
        """Rank likely pass moments across a fully analyzed clip using smoothed metric kinematics.

        Each item in frame_records expects:
            frame_index, timestamp_ms, ball_pitch (x,y)|None, ball_px (x,y)|None,
            ball_interpolated (bool), players: list of dicts with track_id, team_id, pitch_xy, foot_px
        """
        n = len(frame_records)
        if n < 6 or fps <= 0:
            return []

        # Build series preferring metric pitch coords when consistently present
        use_pitch = sum(1 for r in frame_records if r.get("ball_pitch") is not None) >= max(5, int(n * 0.25))
        coords: List[Optional[np.ndarray]] = []
        for r in frame_records:
            val = r.get("ball_pitch") if use_pitch else r.get("ball_px")
            if val is None or r.get("ball_interpolated"):
                # Keep interpolated points if pitch series would otherwise be too sparse
                if val is not None and not r.get("ball_interpolated", False):
                    coords.append(np.asarray(val, dtype=np.float64))
                elif val is not None:
                    coords.append(np.asarray(val, dtype=np.float64))
                else:
                    coords.append(None)
            else:
                coords.append(np.asarray(val, dtype=np.float64))

        raw_candidates: List[PassEvent] = []
        win = max(2, int(self.config.smoothing_window))

        for i in range(win, n - win):
            p_prev = coords[i - win]
            p_curr = coords[i]
            p_next = coords[i + win]
            if p_prev is None or p_curr is None or p_next is None:
                continue

            f_prev = frame_records[i - win]["frame_index"]
            f_curr = frame_records[i]["frame_index"]
            f_next = frame_records[i + win]["frame_index"]
            dt1 = max(1e-3, (f_curr - f_prev) / fps)
            dt2 = max(1e-3, (f_next - f_curr) / fps)

            v1 = (p_curr - p_prev) / dt1
            v2 = (p_next - p_curr) / dt2
            speed_before = float(np.linalg.norm(v1))
            speed_after = float(np.linalg.norm(v2))
            dv = v2 - v1
            accel = float(np.linalg.norm(dv))
            dir_deg = _angle_between_vectors((v1[0], v1[1]), (v2[0], v2[1]))

            # Reject impossible teleportation glitches
            max_speed = 45.0 if use_pitch else 1800.0
            if speed_after > max_speed or speed_before > max_speed:
                continue

            # Nearest player at frame i
            players = frame_records[i].get("players", [])
            if not players:
                continue

            min_d = float("inf")
            passer = None
            for pl in players:
                if pl.get("role") == "referee" or pl.get("team_id") == "referee":
                    continue
                pos = pl.get("pitch_xy") if use_pitch else pl.get("foot_px")
                if pos is None:
                    continue
                d = float(np.hypot(p_curr[0] - pos[0], p_curr[1] - pos[1]))
                if d < min_d:
                    min_d = d
                    passer = pl

            prox_lim = self.config.ball_proximity_radius_m if use_pitch else self.config.ball_proximity_radius_px
            if passer is None or min_d > prox_lim * 1.4:
                continue

            # Threshold adapts to pitch-meters/s vs pixels/s
            min_accel = self.config.min_kick_speed_mps if use_pitch else 180.0
            if accel < min_accel and dir_deg < self.config.min_direction_change_deg:
                continue

            # Check departure score: is the ball moving farther from passer over the next few frames?
            depart_bonus = 0.0
            look_ahead = min(n - 1, i + win * 2)
            p_la = coords[look_ahead]
            passer_pos = passer.get("pitch_xy") if use_pitch else passer.get("foot_px")
            if p_la is not None and passer_pos is not None:
                d_later = float(np.hypot(p_la[0] - passer_pos[0], p_la[1] - passer_pos[1]))
                if d_later > min_d + (1.2 if use_pitch else 25.0):
                    depart_bonus = 0.22

            prox_score = max(0.0, 1.0 - min_d / (prox_lim * 1.5))
            accel_score = min(1.0, accel / (min_accel * 3.0))
            angle_score = min(1.0, dir_deg / 90.0)
            obs_bonus = 0.10 if not frame_records[i].get("ball_interpolated", False) else -0.10
            conf = float(np.clip(0.40 * accel_score + 0.22 * prox_score + 0.18 * angle_score + depart_bonus + obs_bonus, 0.0, 0.99))

            if conf < 0.38:
                continue

            # Guess receiver by finding closest attacking teammate to ball ~15-35 frames ahead
            receiver_id = _guess_receiver(frame_records, i, passer.get("team_id"), passer.get("track_id"), use_pitch)
            b_px = frame_records[i].get("ball_px") or (0.0, 0.0)
            raw_candidates.append(
                PassEvent(
                    frame_index=int(f_curr),
                    timestamp_ms=float(frame_records[i]["timestamp_ms"]),
                    passer_id=passer.get("track_id"),
                    receiver_id=receiver_id,
                    ball_position=(float(b_px[0]), float(b_px[1])),
                    velocity_before=(float(v1[0]), float(v1[1])),
                    velocity_after=(float(v2[0]), float(v2[1])),
                    accel_magnitude=accel,
                    is_manual=False,
                    confidence=conf,
                    direction_change_deg=dir_deg,
                )
            )

        # Non-maximum suppression across cooldown window
        raw_candidates.sort(key=lambda e: e.confidence, reverse=True)
        kept: List[PassEvent] = []
        for cand in raw_candidates:
            if all(abs(cand.frame_index - k.frame_index) >= self.config.pass_cooldown_frames for k in kept):
                kept.append(cand)
            if len(kept) >= self.config.max_pass_candidates:
                break
        kept.sort(key=lambda e: e.confidence, reverse=True)
        return kept

    def _find_closest_player(
        self,
        point: Tuple[float, float],
        players: List[DetectedObject],
    ) -> Optional[DetectedObject]:
        if not players:
            return None
        px, py = point
        best_player = None
        min_dist = float("inf")
        for p in players:
            foot_x, foot_y = p.bottom_center
            dist = float(np.hypot(px - foot_x, py - foot_y))
            if dist < min_dist:
                min_dist = dist
                best_player = p
        return best_player


def _angle_between_vectors(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    n1 = float(np.hypot(v1[0], v1[1]))
    n2 = float(np.hypot(v2[0], v2[1]))
    if n1 < 1e-4 or n2 < 1e-4:
        return 0.0
    cos_t = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def _project_pt(pt: Tuple[float, float], h: np.ndarray) -> Optional[Tuple[float, float]]:
    v = h.astype(np.float64) @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    if abs(v[2]) < 1e-9:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def _guess_receiver(
    frame_records: Sequence[dict],
    pass_idx: int,
    passer_team: Optional[str],
    passer_id: Optional[int],
    use_pitch: bool,
) -> Optional[int]:
    if not passer_team or passer_team not in ("team_a", "team_b"):
        return None
    n = len(frame_records)
    best_id: Optional[int] = None
    best_dist = float("inf")
    for k in range(pass_idx + 8, min(n, pass_idx + 45), 3):
        rec = frame_records[k]
        b_pos = rec.get("ball_pitch") if use_pitch else rec.get("ball_px")
        if b_pos is None:
            continue
        for pl in rec.get("players", []):
            if pl.get("team_id") != passer_team or pl.get("track_id") == passer_id:
                continue
            pos = pl.get("pitch_xy") if use_pitch else pl.get("foot_px")
            if pos is None:
                continue
            d = float(np.hypot(b_pos[0] - pos[0], b_pos[1] - pos[1]))
            if d < best_dist:
                best_dist = d
                best_id = pl.get("track_id")
    limit = 4.5 if use_pitch else 110.0
    return best_id if best_dist <= limit else None

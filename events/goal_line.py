"""Goal-line technology (GLT) check under FIFA Law 10 (stretch feature).

Flags candidate goal-crossing moments when the ball center minus ball radius
(0.11m) crosses either goal line strictly between the goalposts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from config import PitchConfig


@dataclass
class GoalLineEvent:
    """Result of evaluating whether the whole ball crossed a goal line."""

    crossed: bool
    side: str  # 'left' (X=0) | 'right' (X=105)
    frame_index: int
    timestamp_ms: float
    ball_pitch_xy: Tuple[float, float]
    depth_crossed_cm: float
    confidence: float
    explanation: str

    def to_dict(self) -> dict:
        return {
            "crossed": self.crossed,
            "side": self.side,
            "frame_index": self.frame_index,
            "timestamp_ms": round(self.timestamp_ms, 1),
            "ball_pitch_xy": [round(self.ball_pitch_xy[0], 2), round(self.ball_pitch_xy[1], 2)],
            "depth_crossed_cm": round(self.depth_crossed_cm, 1),
            "confidence": round(self.confidence, 2),
            "explanation": self.explanation,
        }


class GoalLineDetector:
    """Checks FIFA Law 10 goal-line crossing using calibrated pitch coordinates."""

    def __init__(self, pitch_config: Optional[PitchConfig] = None):
        self.pitch = pitch_config or PitchConfig()

    def check_frame(
        self,
        ball_pitch_xy: Optional[Tuple[float, float]],
        frame_index: int,
        timestamp_ms: float = 0.0,
        homography_confidence: float = 0.8,
        interpolated: bool = False,
    ) -> Optional[GoalLineEvent]:
        """Return a GoalLineEvent if the ball is across the line between the posts."""
        if ball_pitch_xy is None:
            return None
        bx, by = float(ball_pitch_xy[0]), float(ball_pitch_xy[1])
        yc = self.pitch.pitch_width / 2.0
        half_goal = self.pitch.goal_width / 2.0
        r = self.pitch.ball_radius

        between_posts = (yc - half_goal + r * 0.25) <= by <= (yc + half_goal - r * 0.25)
        if not between_posts:
            return None

        depth_right = (bx - r) - self.pitch.pitch_length
        depth_left = (0.0 - bx) - r
        conf = max(0.2, min(0.95, homography_confidence * (0.75 if interpolated else 1.0)))

        if depth_right > 0.0:
            return GoalLineEvent(
                crossed=True,
                side="right",
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                ball_pitch_xy=(bx, by),
                depth_crossed_cm=depth_right * 100.0,
                confidence=conf,
                explanation=(
                    f"Ball wholly over right goal line by {depth_right * 100.0:.1f} cm "
                    f"(X={bx:.2f}m, Y={by:.2f}m). Single-camera height parallax may apply."
                ),
            )
        if depth_left > 0.0:
            return GoalLineEvent(
                crossed=True,
                side="left",
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                ball_pitch_xy=(bx, by),
                depth_crossed_cm=depth_left * 100.0,
                confidence=conf,
                explanation=(
                    f"Ball wholly over left goal line by {depth_left * 100.0:.1f} cm "
                    f"(X={bx:.2f}m, Y={by:.2f}m). Single-camera height parallax may apply."
                ),
            )
        return None

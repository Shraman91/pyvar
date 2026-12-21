"""Event detection, FIFA Law 11 offside, and goal-line subpackage."""

from .goal_line import GoalLineDetector, GoalLineEvent
from .offside import (
    AttackerEvaluation,
    OffsideDetector,
    OffsideResult,
    PlayerPitchPosition,
    compute_dynamic_uncertainty_cm,
    extract_law11_player_position,
    infer_attack_direction,
)
from .pass_detector import PassDetector, PassEvent

__all__ = [
    "AttackerEvaluation",
    "GoalLineDetector",
    "GoalLineEvent",
    "OffsideDetector",
    "OffsideResult",
    "PassDetector",
    "PassEvent",
    "PlayerPitchPosition",
    "compute_dynamic_uncertainty_cm",
    "extract_law11_player_position",
    "infer_attack_direction",
]

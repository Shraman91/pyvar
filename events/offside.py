"""FIFA Law 11 Offside geometric reasoning engine.

Implements semi-automated offside logic supporting:
  - Legal scoring body-part projection via pose keypoints (excludes elbows/wrists)
  - Correct vertical-to-grass ground drop (avoids elevated-head homography error)
  - Halfway-line clamping, behind-ball cutbacks, sweeper-keeper handling
  - Restart exemptions (throw-in, corner kick, goal kick)
  - Dynamic uncertainty budget (reprojection error + frame-rate sampling + perspective)
  - MARGINAL / too-close-to-call detection inside the uncertainty band
  - Full per-attacker evaluation breakdown & automatic attack-direction inference
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
import numpy as np

from config import OffsideConfig, PitchConfig

logger = logging.getLogger("pyvar.offside")

EXEMPT_RESTARTS = {"throw_in", "corner", "corner_kick", "goal_kick"}


@dataclass
class PlayerPitchPosition:
    """Represents a player projected onto the 2D pitch plane in meters."""

    track_id: int
    team_id: str  # 'team_a', 'team_b', 'referee', 'goalkeeper'
    pitch_x: float  # Along length of pitch [0, 105] meters
    pitch_y: float  # Across width of pitch [0, 68] meters
    image_coords: Tuple[float, float] = (0.0, 0.0)
    role: str = "outfield"  # 'outfield' | 'goalkeeper' | 'referee'
    body_part: str = "foot"  # 'head' | 'shoulder' | 'hip' | 'knee' | 'ankle' | 'bbox'
    body_part_px: Optional[Tuple[float, float]] = None
    ground_drop_px: Optional[Tuple[float, float]] = None
    pose_confidence: float = 0.0
    speed_mps: float = 0.0


@dataclass
class AttackerEvaluation:
    """Per-attacker offside evaluation result."""

    track_id: int
    pitch_x: float
    pitch_y: float
    margin_m: float
    margin_cm: float
    verdict: str
    is_offside: bool
    marginal: bool
    body_part: str
    pose_confidence: float
    body_part_px: Optional[Tuple[float, float]] = None
    ground_drop_px: Optional[Tuple[float, float]] = None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "pitch_x": round(self.pitch_x, 2),
            "pitch_y": round(self.pitch_y, 2),
            "margin_m": round(self.margin_m, 3),
            "margin_cm": round(self.margin_cm, 1),
            "verdict": self.verdict,
            "is_offside": self.is_offside,
            "marginal": self.marginal,
            "body_part": self.body_part,
            "pose_confidence": round(self.pose_confidence, 2),
            "body_part_px": [round(v, 1) for v in self.body_part_px] if self.body_part_px else None,
            "ground_drop_px": [round(v, 1) for v in self.ground_drop_px] if self.ground_drop_px else None,
        }


@dataclass
class OffsideResult:
    """Structured decision output for a FIFA Law 11 offside evaluation."""

    is_offside: bool
    verdict: str  # 'OFFSIDE' | 'ONSIDE' | 'MARGINAL' | 'IN_OWN_HALF' | 'BEHIND_BALL' | 'RESTART_EXEMPT' | 'LOW_CONFIDENCE'
    margin_m: float
    margin_cm: float
    confidence: float
    attacker_id: Optional[int]
    defender_id: Optional[int]
    offside_line_x_pitch: float  # Effective Law 11 reference line (defender, ball, or halfway)
    attacker_x_pitch: float
    ball_x_pitch: float
    goal_line_x_pitch: float
    attack_direction: str
    margin_of_error_cm: float
    explanation: str

    # Extended telemetry
    second_last_defender_x_pitch: float = 0.0
    reference_source: str = "defender"  # 'defender' | 'ball' | 'halfway_line'
    marginal: bool = False
    restart_type: str = "open_play"
    attacker_body_part: str = "foot"
    defender_body_part: str = "foot"
    attacker_drop_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    defender_drop_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    uncertainty_breakdown: Dict[str, float] = field(default_factory=dict)
    attacker_evaluations: List[AttackerEvaluation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "is_offside": self.is_offside,
            "verdict": self.verdict,
            "marginal": self.marginal,
            "margin_m": round(self.margin_m, 3),
            "margin_cm": round(self.margin_cm, 1),
            "confidence": round(self.confidence, 2),
            "attacker_id": self.attacker_id,
            "defender_id": self.defender_id,
            "offside_line_x_pitch": round(self.offside_line_x_pitch, 2),
            "second_last_defender_x_pitch": round(self.second_last_defender_x_pitch, 2),
            "reference_source": self.reference_source,
            "attacker_x_pitch": round(self.attacker_x_pitch, 2),
            "ball_x_pitch": round(self.ball_x_pitch, 2),
            "goal_line_x_pitch": round(self.goal_line_x_pitch, 2),
            "attack_direction": self.attack_direction,
            "restart_type": self.restart_type,
            "attacker_body_part": self.attacker_body_part,
            "defender_body_part": self.defender_body_part,
            "attacker_drop_px": (
                [[round(v, 1) for v in self.attacker_drop_px[0]], [round(v, 1) for v in self.attacker_drop_px[1]]]
                if self.attacker_drop_px
                else None
            ),
            "defender_drop_px": (
                [[round(v, 1) for v in self.defender_drop_px[0]], [round(v, 1) for v in self.defender_drop_px[1]]]
                if self.defender_drop_px
                else None
            ),
            "margin_of_error_cm": round(self.margin_of_error_cm, 1),
            "uncertainty_breakdown": {k: round(v, 1) for k, v in self.uncertainty_breakdown.items()},
            "margin_of_error_note": (
                f"±{self.margin_of_error_cm:.1f} cm assistive tolerance "
                f"(single-camera perspective, calibration & frame-rate sampling limits)"
            ),
            "explanation": self.explanation,
            "attacker_evaluations": [e.to_dict() for e in self.attacker_evaluations],
            "warnings": self.warnings,
        }


def infer_attack_direction(
    attackers: List[PlayerPitchPosition],
    defenders: List[PlayerPitchPosition],
    ball_pos: Optional[Tuple[float, float]] = None,
    pitch_length: float = 105.0,
) -> str:
    """Infer whether attackers are moving toward the right goal (X=105) or left goal (X=0)."""
    mid = pitch_length / 2.0
    # 1. Strongest cue: defending goalkeeper location
    gks = [d for d in defenders if d.role == "goalkeeper" or d.team_id == "goalkeeper"]
    if gks:
        avg_gk_x = float(np.mean([g.pitch_x for g in gks]))
        return "right" if avg_gk_x >= mid else "left"
    # 2. Mean defender X vs mean attacker X
    if defenders and attackers:
        def_mean = float(np.mean([d.pitch_x for d in defenders]))
        att_mean = float(np.mean([a.pitch_x for a in attackers]))
        if abs(def_mean - att_mean) > 1.0:
            return "right" if def_mean > att_mean else "left"
    # 3. Ball side fallback
    if ball_pos is not None:
        return "right" if ball_pos[0] >= mid else "left"
    return "right"


def compute_dynamic_uncertainty_cm(
    base_perspective_cm: float = 5.0,
    reprojection_error_m: float = 0.0,
    pixel_err_m: float = 0.0,
    fps: float = 30.0,
    relative_speed_mps: float = 0.0,
    override_cm: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Estimate combined single-camera VAR uncertainty band (in cm, RSS combination)."""
    if override_cm > 0:
        return float(override_cm), {"override_cm": float(override_cm)}

    reproj_cm = max(0.0, reprojection_error_m * 100.0)
    pixel_cm = max(0.0, pixel_err_m * 100.0)
    # Half a frame interval at relative speed represents average kick-timing error
    sampling_cm = (max(0.0, relative_speed_mps) * (0.5 / max(1.0, fps))) * 100.0
    total_cm = float(np.sqrt(base_perspective_cm ** 2 + reproj_cm ** 2 + pixel_cm ** 2 + sampling_cm ** 2))
    total_cm = float(np.clip(total_cm, base_perspective_cm, 95.0))
    return total_cm, {
        "perspective_cm": base_perspective_cm,
        "calibration_cm": reproj_cm,
        "localization_cm": pixel_cm,
        "sampling_cm": sampling_cm,
        "total_cm": total_cm,
    }


def extract_law11_player_position(
    player,
    homography_estimator,
    attack_direction: str,
    mode: str = "pose",
    pitch_length: float = 105.0,
) -> PlayerPitchPosition:
    """Project a DetectedObject onto the pitch plane using Law 11 scoring body parts.

    When mode=='pose' and valid pose keypoints exist, inspects only legal scoring
    parts (head, shoulders, hips, knees, ankles — strictly excluding elbows/wrists)
    and drops the furthest-forward keypoint vertically to the player's ground anchor
    plane (kp_x, foot_y) before applying the homography. This eliminates the classic
    single-camera error of projecting an elevated head backward across the pitch!
    """
    from detection.detector import KEYPOINT_LABELS, LAW11_SCORING_KEYPOINTS

    foot_x, foot_y = player.ground_anchor()
    foot_pitch = homography_estimator.frame_to_pitch(np.array([foot_x, foot_y], dtype=np.float32))
    chosen_x_pitch = float(foot_pitch[0])
    chosen_y_pitch = float(foot_pitch[1])
    body_part = "foot"
    kp_px: Tuple[float, float] = (foot_x, foot_y)
    drop_px: Tuple[float, float] = (foot_x, foot_y)
    pose_conf = 0.0

    kps = getattr(player, "pose_keypoints", None)
    if mode == "pose" and kps and len(kps) >= 17:
        best_score = chosen_x_pitch
        found = False
        for idx in LAW11_SCORING_KEYPOINTS:
            kx, ky, kc = kps[idx]
            if kc < 0.30:
                continue
            # Drop vertically to player's grass contact plane (prevents elevated-body distortion)
            ground_y = foot_y if idx not in (15, 16) else max(ky, foot_y - 4.0)
            drop_pt = np.array([kx, ground_y], dtype=np.float32)
            p_proj = homography_estimator.frame_to_pitch(drop_pt)
            px_val = float(p_proj[0])
            # Sanity bound: body part cannot be > 2.0m away horizontally from foot anchor
            if abs(px_val - float(foot_pitch[0])) > 2.0:
                continue
            is_further = (px_val > best_score) if attack_direction == "right" else (px_val < best_score)
            if not found or is_further:
                found = True
                best_score = px_val
                chosen_x_pitch = px_val
                chosen_y_pitch = float(foot_pitch[1])
                body_part = KEYPOINT_LABELS.get(idx, "body")
                kp_px = (float(kx), float(ky))
                drop_px = (float(kx), float(ground_y))
                pose_conf = float(kc)

    elif mode == "leading_edge":
        edge_x = player.x2 if attack_direction == "right" else player.x1
        # Use foot Y to project bbox edge onto ground plane (approximate shoulder/toe lean)
        edge_pitch = homography_estimator.frame_to_pitch(np.array([edge_x, foot_y], dtype=np.float32))
        if abs(float(edge_pitch[0]) - float(foot_pitch[0])) <= 1.5:
            chosen_x_pitch = float(edge_pitch[0])
            body_part = "bbox_edge"
            kp_px = (float(edge_x), float(player.y1 + player.height * 0.30))
            drop_px = (float(edge_x), float(foot_y))

    return PlayerPitchPosition(
        track_id=player.track_id if player.track_id is not None else -1,
        team_id=player.team_id or "unclassified",
        pitch_x=float(np.clip(chosen_x_pitch, -5.0, pitch_length + 5.0)),
        pitch_y=float(chosen_y_pitch),
        image_coords=(foot_x, foot_y),
        role=getattr(player, "role", None) or ("goalkeeper" if player.team_id == "goalkeeper" else "outfield"),
        body_part=body_part,
        body_part_px=kp_px,
        ground_drop_px=drop_px,
        pose_confidence=pose_conf,
    )


class OffsideDetector:
    """Evaluates offside status according to FIFA Law 11."""

    def __init__(
        self,
        offside_config: Optional[OffsideConfig] = None,
        pitch_config: Optional[PitchConfig] = None,
    ):
        self.config = offside_config or OffsideConfig()
        self.pitch_config = pitch_config or PitchConfig()

    def evaluate_offside(
        self,
        attackers: List[PlayerPitchPosition],
        defenders: List[PlayerPitchPosition],
        ball_pos: Tuple[float, float],
        target_attacker_id: Optional[int] = None,
        direction: Optional[str] = None,
        restart_type: Optional[str] = None,
        homography_confidence: float = 0.95,
        reprojection_error_m: float = 0.0,
        fps: float = 30.0,
        pixel_err_m: float = 0.0,
        check_marginal: bool = False,
    ) -> OffsideResult:
        """Evaluate FIFA Law 11 offside condition at the pass moment.

        Args:
            attackers: Attacking players in metric pitch coordinates.
            defenders: Defending players (including goalkeeper) in metric pitch coordinates.
            ball_pos: (ball_x, ball_y) in meters.
            target_attacker_id: Specific receiving attacker (None = furthest active attacker).
            direction: 'right', 'left', or 'auto'.
            restart_type: 'open_play', 'throw_in', 'corner', or 'goal_kick'.
            homography_confidence: Calibration quality score [0..1].
            reprojection_error_m: Calibration reprojection error (meters).
            fps: Source video frame rate for sampling uncertainty.
            pixel_err_m: Local pixel localization error mapped to meters.
            check_marginal: When True, margins inside the dynamic uncertainty band
                yield verdict='MARGINAL' (enabled by pipeline/API; off by default
                so pure synthetic unit tests keep exact deterministic verdicts).
        """
        raw_dir = (direction or self.config.attack_direction).lower()
        if raw_dir == "auto":
            dir_mode = infer_attack_direction(attackers, defenders, ball_pos, self.pitch_config.pitch_length)
        else:
            dir_mode = raw_dir

        restart = (restart_type or self.config.restart_type or "open_play").lower()
        halfway_x = self.pitch_config.pitch_length / 2.0
        goal_line_x = self.pitch_config.pitch_length if dir_mode == "right" else 0.0
        ball_x = float(ball_pos[0])
        warnings: List[str] = []

        # Restart exemption under FIFA Law 11 (throw-in, corner kick, goal kick)
        if restart in EXEMPT_RESTARTS:
            ref_x = ball_x
            att = attackers[0] if attackers else None
            return OffsideResult(
                is_offside=False,
                verdict="RESTART_EXEMPT",
                margin_m=0.0,
                margin_cm=0.0,
                confidence=1.0,
                attacker_id=att.track_id if att else target_attacker_id,
                defender_id=None,
                offside_line_x_pitch=ref_x,
                attacker_x_pitch=att.pitch_x if att else 0.0,
                ball_x_pitch=ball_x,
                goal_line_x_pitch=goal_line_x,
                attack_direction=dir_mode,
                margin_of_error_cm=0.0,
                second_last_defender_x_pitch=ref_x,
                reference_source="restart",
                restart_type=restart,
                explanation=f"No offside offense is possible directly from a {restart.replace('_', ' ')} (FIFA Law 11).",
                warnings=warnings,
            )

        if homography_confidence < 0.30:
            warnings.append(
                f"Low pitch calibration confidence ({homography_confidence:.2f}). Calibrate manually for a reliable verdict."
            )

        if len(defenders) < 2:
            warnings.append("Fewer than 2 defenders visible — goalkeeper or backline may be off-camera.")
            return OffsideResult(
                is_offside=False,
                verdict="LOW_CONFIDENCE" if check_marginal else "ONSIDE",
                margin_m=0.0,
                margin_cm=0.0,
                confidence=0.35,
                attacker_id=target_attacker_id,
                defender_id=defenders[0].track_id if defenders else None,
                offside_line_x_pitch=0.0 if dir_mode == "left" else self.pitch_config.pitch_length,
                attacker_x_pitch=0.0,
                ball_x_pitch=ball_x,
                goal_line_x_pitch=goal_line_x,
                attack_direction=dir_mode,
                margin_of_error_cm=self.config.margin_of_error_cm,
                second_last_defender_x_pitch=0.0 if dir_mode == "left" else self.pitch_config.pitch_length,
                explanation="Fewer than 2 defending players available on pitch.",
                warnings=warnings,
            )

        if not attackers:
            raise ValueError("No attacking players provided to evaluate offside.")

        # Sort defenders from closest to their own goal line outward
        if dir_mode == "right":
            sorted_defenders = sorted(defenders, key=lambda p: p.pitch_x, reverse=True)
            second_last = sorted_defenders[1]
            def_line_x = second_last.pitch_x
            # Effective reference line is furthest forward of {2nd-last defender, ball, halfway line}
            if ball_x >= def_line_x and ball_x >= halfway_x:
                reference_x, ref_source = ball_x, "ball"
            elif halfway_x >= def_line_x:
                reference_x, ref_source = halfway_x, "halfway_line"
            else:
                reference_x, ref_source = def_line_x, "defender"
            leading_attacker = max(attackers, key=lambda p: p.pitch_x)
        else:
            sorted_defenders = sorted(defenders, key=lambda p: p.pitch_x, reverse=False)
            second_last = sorted_defenders[1]
            def_line_x = second_last.pitch_x
            if ball_x <= def_line_x and ball_x <= halfway_x:
                reference_x, ref_source = ball_x, "ball"
            elif halfway_x <= def_line_x:
                reference_x, ref_source = halfway_x, "halfway_line"
            else:
                reference_x, ref_source = def_line_x, "defender"
            leading_attacker = min(attackers, key=lambda p: p.pitch_x)

        # Select target attacker
        if target_attacker_id is not None:
            attacker = next((p for p in attackers if p.track_id == target_attacker_id), None)
            if attacker is None:
                attacker = leading_attacker
                warnings.append(f"Requested attacker #{target_attacker_id} not visible; evaluated leading attacker #{attacker.track_id}.")
        else:
            attacker = leading_attacker

        # Dynamic uncertainty budget (cm)
        rel_speed = max(attacker.speed_mps, second_last.speed_mps, self.config.assumed_sprint_speed_mps * 0.5)
        uncertainty_cm, breakdown = compute_dynamic_uncertainty_cm(
            base_perspective_cm=self.config.margin_of_error_cm,
            reprojection_error_m=reprojection_error_m,
            pixel_err_m=pixel_err_m,
            fps=fps,
            relative_speed_mps=rel_speed,
            override_cm=self.config.marginal_zone_override_cm,
        )

        # Evaluate EVERY attacker for the interactive table / radar click-to-inspect
        evals: List[AttackerEvaluation] = []
        for att in attackers:
            verdict_i, is_off_i, marg_i, m_m = self._classify_single(
                att.pitch_x, def_line_x, ball_x, halfway_x, reference_x, dir_mode, uncertainty_cm, check_marginal
            )
            evals.append(
                AttackerEvaluation(
                    track_id=att.track_id,
                    pitch_x=att.pitch_x,
                    pitch_y=att.pitch_y,
                    margin_m=m_m,
                    margin_cm=m_m * 100.0,
                    verdict=verdict_i,
                    is_offside=is_off_i,
                    marginal=marg_i,
                    body_part=att.body_part,
                    pose_confidence=att.pose_confidence,
                    body_part_px=att.body_part_px,
                    ground_drop_px=att.ground_drop_px,
                )
            )
        evals.sort(key=lambda e: e.margin_m, reverse=True)

        verdict, is_offside, is_marginal, margin_m = self._classify_single(
            attacker.pitch_x, def_line_x, ball_x, halfway_x, reference_x, dir_mode, uncertainty_cm, check_marginal
        )
        margin_cm = margin_m * 100.0

        # Confidence combines calibration quality with distance-outside-uncertainty-band
        margin_ratio = abs(margin_cm) / max(1.0, uncertainty_cm)
        separation_conf = float(np.clip(0.55 + 0.42 * min(1.0, margin_ratio / 2.5), 0.40, 0.99))
        confidence = float(np.clip(homography_confidence * 0.55 + separation_conf * 0.45, 0.15, 0.99))

        att_drop = (attacker.body_part_px, attacker.ground_drop_px) if attacker.body_part_px and attacker.ground_drop_px else None
        def_drop = (second_last.body_part_px, second_last.ground_drop_px) if second_last.body_part_px and second_last.ground_drop_px else None

        if any(d.role == "goalkeeper" or d.team_id == "goalkeeper" for d in sorted_defenders[:2]):
            if sorted_defenders[1].role == "goalkeeper" or sorted_defenders[1].team_id == "goalkeeper":
                warnings.append("Goalkeeper is positioned ahead of an outfield defender and sets the 2nd-last defender line.")

        explanation = (
            f"Attacker #{attacker.track_id} ({attacker.body_part}, X={attacker.pitch_x:.2f}m) vs "
            f"{ref_source.replace('_', ' ')} line (X={reference_x:.2f}m; 2nd-last def #{second_last.track_id} "
            f"X={def_line_x:.2f}m, ball X={ball_x:.2f}m). "
            f"Verdict: {verdict} ({margin_m:+.2f}m, ±{uncertainty_cm:.1f}cm)."
        )

        return OffsideResult(
            is_offside=is_offside,
            verdict=verdict,
            margin_m=margin_m,
            margin_cm=margin_cm,
            confidence=confidence,
            attacker_id=attacker.track_id,
            defender_id=second_last.track_id,
            offside_line_x_pitch=reference_x,
            attacker_x_pitch=attacker.pitch_x,
            ball_x_pitch=ball_x,
            goal_line_x_pitch=goal_line_x,
            attack_direction=dir_mode,
            margin_of_error_cm=uncertainty_cm,
            explanation=explanation,
            second_last_defender_x_pitch=def_line_x,
            reference_source=ref_source,
            marginal=is_marginal,
            restart_type=restart,
            attacker_body_part=attacker.body_part,
            defender_body_part=second_last.body_part,
            attacker_drop_px=att_drop,
            defender_drop_px=def_drop,
            uncertainty_breakdown=breakdown,
            attacker_evaluations=evals,
            warnings=warnings,
        )

    @staticmethod
    def _classify_single(
        att_x: float,
        def_line_x: float,
        ball_x: float,
        halfway_x: float,
        reference_x: float,
        dir_mode: str,
        uncertainty_cm: float,
        check_marginal: bool,
    ) -> Tuple[str, bool, bool, float]:
        """Return (verdict, is_offside, is_marginal, signed_margin_m)."""
        if dir_mode == "right":
            margin_m = att_x - reference_x
            if att_x <= halfway_x:
                return "IN_OWN_HALF", False, False, margin_m
            if att_x <= ball_x:
                return "BEHIND_BALL", False, False, margin_m
            if check_marginal and abs(margin_m * 100.0) <= uncertainty_cm:
                return "MARGINAL", False, True, margin_m
            if att_x > def_line_x:
                return "OFFSIDE", True, False, margin_m
            return "ONSIDE", False, False, margin_m
        else:
            margin_m = reference_x - att_x
            if att_x >= halfway_x:
                return "IN_OWN_HALF", False, False, margin_m
            if att_x >= ball_x:
                return "BEHIND_BALL", False, False, margin_m
            if check_marginal and abs(margin_m * 100.0) <= uncertainty_cm:
                return "MARGINAL", False, True, margin_m
            if att_x < def_line_x:
                return "OFFSIDE", True, False, margin_m
            return "ONSIDE", False, False, margin_m

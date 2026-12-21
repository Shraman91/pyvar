"""Unit tests for upgraded pyvar modules: Law 11 edge cases, CMC, Ball Kalman, Goal-Line, 29-kp pitch."""

import numpy as np
import pytest

from config import OffsideConfig, PitchConfig
from detection.ball_tracker import BallKalmanTracker, interpolate_ball_gaps
from detection.cmc import propagate_homography
from detection.detector import DetectedObject
from events.goal_line import GoalLineDetector
from events.offside import (
    OffsideDetector,
    PlayerPitchPosition,
    compute_dynamic_uncertainty_cm,
    extract_law11_player_position,
    infer_attack_direction,
)
from pitch.homography import HomographyEstimator, get_all_named_landmarks
from pitch.keypoint_detector import build_fifa_29_keypoints


def test_cutback_ball_ahead_of_defender_sets_reference_line():
    """When ball is ahead of 2nd-last defender, effective line must be the BALL, not the defender."""
    det = OffsideDetector(OffsideConfig(), PitchConfig())
    defenders = [
        PlayerPitchPosition(1, "team_b", 103.0, 34.0, role="goalkeeper"),
        PlayerPitchPosition(2, "team_b", 82.0, 28.0),
    ]
    attackers = [
        PlayerPitchPosition(10, "team_a", 90.0, 36.0),
    ]
    res = det.evaluate_offside(attackers, defenders, ball_pos=(93.0, 20.0), direction="right")
    assert res.is_offside is False
    assert res.verdict == "BEHIND_BALL"
    assert res.reference_source == "ball"
    assert pytest.approx(res.offside_line_x_pitch, 0.01) == 93.0
    assert pytest.approx(res.second_last_defender_x_pitch, 0.01) == 82.0


def test_sweeper_keeper_becomes_second_last_defender():
    """If GK rushes past an outfield defender, the GK sets the offside line."""
    det = OffsideDetector(OffsideConfig(), PitchConfig())
    defenders = [
        PlayerPitchPosition(1, "goalkeeper", 86.0, 34.0, role="goalkeeper"),
        PlayerPitchPosition(2, "team_b", 101.0, 32.0, role="outfield"),  # outfielder covering goal line
        PlayerPitchPosition(3, "team_b", 75.0, 20.0, role="outfield"),
    ]
    attackers = [PlayerPitchPosition(10, "team_a", 88.5, 36.0)]
    res = det.evaluate_offside(attackers, defenders, ball_pos=(70.0, 34.0), direction="right")
    assert res.is_offside is True
    assert res.defender_id == 1
    assert pytest.approx(res.offside_line_x_pitch, 0.01) == 86.0
    assert pytest.approx(res.margin_m, 0.01) == 2.5


def test_restart_exemptions_no_offside():
    """Throw-in, corner kick, and goal kick cannot directly produce offside (Law 11)."""
    det = OffsideDetector(OffsideConfig(), PitchConfig())
    defenders = [
        PlayerPitchPosition(1, "team_b", 103.0, 34.0, role="goalkeeper"),
        PlayerPitchPosition(2, "team_b", 80.0, 30.0),
    ]
    attackers = [PlayerPitchPosition(10, "team_a", 95.0, 34.0)]
    for restart in ("throw_in", "corner", "goal_kick"):
        res = det.evaluate_offside(attackers, defenders, ball_pos=(70.0, 0.0), restart_type=restart, direction="right")
        assert res.is_offside is False
        assert res.verdict == "RESTART_EXEMPT"


def test_marginal_uncertainty_zone():
    """Margins inside the dynamic uncertainty band return MARGINAL when check_marginal=True."""
    det = OffsideDetector(OffsideConfig(margin_of_error_cm=8.0), PitchConfig())
    defenders = [
        PlayerPitchPosition(1, "team_b", 103.0, 34.0, role="goalkeeper"),
        PlayerPitchPosition(2, "team_b", 85.0, 30.0),
    ]
    attackers = [PlayerPitchPosition(10, "team_a", 85.05, 32.0)]  # +5cm
    res = det.evaluate_offside(
        attackers, defenders, ball_pos=(70.0, 34.0), direction="right", fps=24.0, check_marginal=True
    )
    assert res.verdict == "MARGINAL"
    assert res.marginal is True
    assert res.is_offside is False


def test_dynamic_uncertainty_scales_with_fps():
    """Lower FPS increases kick-timing sampling uncertainty."""
    u_24, b_24 = compute_dynamic_uncertainty_cm(base_perspective_cm=5.0, fps=24.0, relative_speed_mps=8.0)
    u_60, b_60 = compute_dynamic_uncertainty_cm(base_perspective_cm=5.0, fps=60.0, relative_speed_mps=8.0)
    assert u_24 > u_60
    assert b_24["sampling_cm"] > b_60["sampling_cm"]


def test_auto_infer_attack_direction():
    gk_right = [PlayerPitchPosition(1, "goalkeeper", 102.0, 34.0, role="goalkeeper")]
    gk_left = [PlayerPitchPosition(1, "goalkeeper", 3.0, 34.0, role="goalkeeper")]
    att = [PlayerPitchPosition(10, "team_a", 70.0, 34.0)]
    assert infer_attack_direction(att, gk_right) == "right"
    assert infer_attack_direction(att, gk_left) == "left"


def test_pose_law11_excludes_arms_and_uses_shoulder():
    """Outstretched arm/wrist must be ignored; leaning shoulder sets the Law 11 line."""
    # Identity-like scaled homography: 10px = 1m
    h = np.diag([0.1, 0.1, 1.0]).astype(np.float32)
    est = HomographyEstimator()
    est.current_homography = h

    kps = [(800.0, 350.0, 0.0)] * 17
    kps[5] = (800.0, 300.0, 0.9)   # left shoulder -> 80.0m
    kps[6] = (808.0, 300.0, 0.9)   # right shoulder -> 80.8m (LEGAL FURTHEST!)
    kps[8] = (825.0, 315.0, 0.95)  # elbow -> 82.5m (EXCLUDED)
    kps[10] = (850.0, 320.0, 0.95) # wrist -> 85.0m (EXCLUDED)
    kps[15] = (798.0, 380.0, 0.9)  # ankle -> 79.8m
    kps[16] = (802.0, 380.0, 0.9)  # ankle -> 80.2m

    player = DetectedObject(
        bbox=(790.0, 270.0, 860.0, 385.0),
        confidence=0.95,
        class_id=0,
        label="player",
        track_id=9,
        team_id="team_a",
        pose_keypoints=kps,
    )
    pos = extract_law11_player_position(player, est, attack_direction="right", mode="pose")
    assert pos.body_part == "shoulder"
    assert pytest.approx(pos.pitch_x, 0.05) == 80.8


def test_ball_kalman_rejects_outlier_and_interpolates_gap():
    tracker = BallKalmanTracker(max_gap_frames=5, max_jump_px=80.0)
    b0 = DetectedObject((96, 96, 104, 104), 0.9, 32, "ball")
    b1 = DetectedObject((106, 96, 114, 104), 0.9, 32, "ball")
    # Huge false-positive jump far away
    outlier = DetectedObject((600, 500, 610, 510), 0.95, 32, "ball")
    b3 = DetectedObject((126, 96, 134, 104), 0.9, 32, "ball")

    assert tracker.update(0, [b0]).interpolated is False
    assert tracker.update(1, [b1]).interpolated is False
    res_gap = tracker.update(2, [outlier])
    assert res_gap is not None and res_gap.interpolated is True
    assert abs(res_gap.center[0] - 120.0) < 25.0
    assert tracker.update(3, [b3]).interpolated is False

    interp = interpolate_ball_gaps(tracker.history, max_gap=5)
    assert abs(interp[2].position[0] - 120.0) < 2.5


def test_propagate_homography_pure_pan():
    # Camera pans +20px in X -> same pitch point now appears 20px further right
    h_prev = np.diag([0.1, 0.1, 1.0])
    motion = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    h_curr = propagate_homography(h_prev, motion)
    assert h_curr is not None
    p = h_curr @ np.array([120.0, 50.0, 1.0])
    assert pytest.approx(p[0] / p[2], 0.01) == 10.0
    assert pytest.approx(p[1] / p[2], 0.01) == 5.0


def test_goal_line_detection():
    gld = GoalLineDetector(PitchConfig())
    assert gld.check_frame((105.05, 34.0), frame_index=10) is None  # partly on line
    ev = gld.check_frame((105.25, 34.0), frame_index=11)
    assert ev is not None and ev.crossed is True and ev.side == "right"
    assert pytest.approx(ev.depth_crossed_cm, 0.5) == 14.0
    assert gld.check_frame((106.0, 5.0), frame_index=12) is None  # wide of goalpost


def test_bowtie_quad_rejected_and_29_keypoints_complete():
    est = HomographyEstimator()
    bowtie_img = np.array([[100, 100], [300, 300], [300, 100], [100, 300]], dtype=np.float32)
    rect_pitch = np.array([[0, 0], [16.5, 0], [16.5, 40.32], [0, 40.32]], dtype=np.float32)
    h, conf = est.compute_from_points(bowtie_img, rect_pitch)
    assert h is None and conf < 0.35

    kps = build_fifa_29_keypoints()
    assert len(kps) == 29
    assert kps[0] == (0.0, 0.0)
    assert kps[25] == (105.0, 68.0)
    landmarks = get_all_named_landmarks()
    assert len(landmarks) == 31

"""Configuration module for pyvar VAR assistant.

All thresholds, pitch dimensions, model parameters, camera calibration,
tracking, offside, and rendering settings live in typed dataclasses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Tuple
import argparse
import json
import logging


@dataclass
class DetectionConfig:
    """Detection and pose estimation configuration."""

    preset: str = "pro"  # 'fast' (yolov8n COCO) | 'pro' (football-specialized YOLO11)
    model_name: str = "yolov8n.pt"
    player_model_path: str = "models/yolo-football-player-detection.pt"
    ball_model_path: str = "models/yolo-football-ball-detection.pt"
    pose_model_path: str = "models/yolov8n-pose.pt"
    pitch_keypoint_model_path: str = "models/soccana-keypoint.pt"
    auto_download_models: bool = True

    player_conf: float = 0.28
    goalkeeper_conf: float = 0.25
    referee_conf: float = 0.25
    ball_conf: float = 0.14
    pose_conf: float = 0.25
    keypoint_conf: float = 0.35
    iou_thresh: float = 0.45
    imgsz: int = 960
    ball_imgsz: int = 960
    enable_ball_tiling: bool = True
    ball_tile_size: int = 640
    ball_tile_overlap: float = 0.2
    enable_pose: bool = True
    enable_synthetic_fallback: bool = True

    device: str = "auto"  # 'cpu', 'cuda', 'mps', or 'auto'
    person_class_id: int = 0
    ball_class_id: int = 32  # Sports ball in COCO


@dataclass
class TrackingConfig:
    """ByteTrack + Camera Motion Compensation + Ball Kalman configuration."""

    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 35
    minimum_matching_threshold: float = 0.78
    frame_rate: int = 30
    track_history_len: int = 90
    enable_cmc: bool = True
    cmc_max_features: int = 400
    cmc_downscale: float = 0.5

    # Ball Kalman filter
    ball_max_gap_frames: int = 12
    ball_max_jump_px: float = 160.0
    ball_process_noise: float = 3.5
    ball_measurement_noise: float = 4.0


@dataclass
class PitchConfig:
    """Standard FIFA football pitch dimensions (meters).

    Coordinate convention (top-down broadcast aligned):
        X in [0, pitch_length]  -> left goal line (0) to right goal line (105)
        Y in [0, pitch_width]   -> far/top touchline (0) to near/bottom touchline (68)
    """

    pitch_length: float = 105.0
    pitch_width: float = 68.0
    penalty_box_length: float = 16.5
    penalty_box_width: float = 40.32
    goal_box_length: float = 5.5
    goal_box_width: float = 18.32
    penalty_spot_dist: float = 11.0
    center_circle_radius: float = 9.15
    goal_width: float = 7.32
    goal_height: float = 2.44
    ball_radius: float = 0.11

    min_calibration_points: int = 4
    min_keypoint_confidence: float = 0.40
    min_homography_confidence: float = 0.45
    homography_smoothing_window: int = 7
    keypoint_refresh_interval: int = 10
    scene_cut_threshold: float = 0.42
    max_reprojection_error_m: float = 2.0

    grass_hsv_lower: Tuple[int, int, int] = (26, 35, 30)
    grass_hsv_upper: Tuple[int, int, int] = (88, 255, 255)


@dataclass
class TeamConfig:
    """Team jersey classification configuration (CIELAB + temporal voting)."""

    n_teams: int = 2
    torso_crop: Tuple[float, float, float, float] = (0.18, 0.52, 0.24, 0.76)
    min_samples_to_fit: int = 6
    refit_after_frames: int = 12
    kmeans_random_state: int = 42
    outlier_lab_distance: float = 48.0
    vote_history_len: int = 25
    use_lab_space: bool = True
    mask_skin_and_white: bool = True


@dataclass
class EventConfig:
    """Pass, kick, and goal-line event detection thresholds."""

    ball_proximity_radius_m: float = 3.2
    ball_proximity_radius_px: float = 75.0
    min_kick_speed_mps: float = 4.5
    velocity_change_threshold: float = 4.5  # m/s^2 proxy or px/frame^2 in uncalibrated mode
    min_direction_change_deg: float = 22.0
    pass_cooldown_frames: int = 12
    smoothing_window: int = 3
    max_pass_candidates: int = 8


@dataclass
class OffsideConfig:
    """FIFA Law 11 offside geometric evaluation configuration."""

    attack_direction: str = "auto"  # 'auto' | 'left' | 'right'
    margin_of_error_cm: float = 5.0  # Baseline single-camera perspective uncertainty
    foot_point_mode: str = "pose"  # 'pose' (Law 11 scoring parts) | 'bottom_center' | 'leading_edge'
    restart_type: str = "open_play"  # 'open_play' | 'throw_in' | 'corner' | 'goal_kick'
    marginal_zone_override_cm: float = 0.0  # Optional fixed zone; 0 uses dynamic uncertainty
    assumed_sprint_speed_mps: float = 7.5  # Used for frame-rate sampling uncertainty
    pixel_localization_err_px: float = 3.0


@dataclass
class RenderConfig:
    """Broadcast-style monochrome SaaS VAR overlay and minimap configuration."""

    theme: str = "monochrome"  # 'monochrome' | 'broadcast'
    show_boxes: bool = True
    show_tracks: bool = True
    show_pose: bool = True
    show_minimap: bool = True
    show_pitch_mesh: bool = False
    show_offside_zone: bool = True
    show_zoom_inset: bool = True
    show_decision_card: bool = True
    show_header: bool = True
    show_ball_reticle: bool = True

    minimap_width: int = 320
    minimap_height: int = 207
    zoom_inset_size: int = 210

    # Monochrome palette (BGR)
    team_a_color: Tuple[int, int, int] = (255, 255, 255)      # Pure White
    team_b_color: Tuple[int, int, int] = (32, 32, 36)         # Obsidian Charcoal
    referee_color: Tuple[int, int, int] = (165, 165, 175)     # Silver
    goalkeeper_color: Tuple[int, int, int] = (220, 220, 225)  # Pearl
    ball_color: Tuple[int, int, int] = (255, 255, 255)        # White
    offside_line_color: Tuple[int, int, int] = (255, 255, 255)
    onside_line_color: Tuple[int, int, int] = (210, 210, 218)

    # Optional broadcast accent palette (BGR)
    accent_offside_color: Tuple[int, int, int] = (48, 48, 240)
    accent_onside_color: Tuple[int, int, int] = (90, 210, 80)
    accent_marginal_color: Tuple[int, int, int] = (35, 195, 250)


@dataclass
class VARConfig:
    """Master configuration encompassing all VAR pipeline components."""

    video_path: str = ""
    output_path: str = "output/pyvar_annotated.mp4"
    stride: int = 1
    manual_calib: bool = False
    debug: bool = False
    log_level: str = "INFO"

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    teams: TeamConfig = field(default_factory=TeamConfig)
    events: EventConfig = field(default_factory=EventConfig)
    offside: OffsideConfig = field(default_factory=OffsideConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "VARConfig":
        """Instantiate or override configuration from parsed CLI arguments."""
        config = cls()
        if getattr(args, "video", None):
            config.video_path = args.video
        if getattr(args, "out", None):
            config.output_path = args.out
        if getattr(args, "stride", None):
            config.stride = max(1, int(args.stride))
        if getattr(args, "attack_direction", None):
            config.offside.attack_direction = args.attack_direction
        if getattr(args, "manual_calib", False):
            config.manual_calib = True
        if getattr(args, "model", None):
            config.detection.model_name = args.model
        if getattr(args, "preset", None):
            config.detection.preset = args.preset
        if getattr(args, "theme", None):
            config.render.theme = args.theme
        if getattr(args, "restart_type", None):
            config.offside.restart_type = args.restart_type
        if getattr(args, "foot_mode", None):
            config.offside.foot_point_mode = args.foot_mode
        if getattr(args, "no_pose", False):
            config.detection.enable_pose = False
        if getattr(args, "debug", False):
            config.debug = True
            config.log_level = "DEBUG"
        return config

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_json(self, path: Path | str) -> None:
        """Export config to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def setup_logger(log_level: str = "INFO") -> logging.Logger:
    """Configure structured logging for pyvar."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logger = logging.getLogger("pyvar")
    logger.setLevel(numeric_level)

    if not logger.handlers:
        console_handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%H:%M:%S",
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger

export interface ClipMeta {
  clip_id: string;
  name: string;
  is_sample: boolean;
  created_at: number;
  video_path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  codec: string;
  size_mb: number;
  has_analysis: boolean;
  has_manual_calibration?: boolean;
  manual_calibration_conf?: number;
  manual_calibration_points?: CalibPoint[];
  has_export: boolean;
  has_decision_png?: boolean;
}

export interface Landmark {
  id: string;
  index: number;
  label: string;
  pitch_x: number;
  pitch_y: number;
}

export interface CalibPoint {
  landmark_id: string;
  label: string;
  image_xy: [number, number];
  pitch_xy: [number, number];
}

export interface PassCandidate {
  frame_index: number;
  timestamp_ms: number;
  passer_id: number | null;
  receiver_id: number | null;
  ball_position: [number, number];
  accel_magnitude: number;
  direction_change_deg: number;
  confidence: number;
  is_manual: boolean;
}

export interface GoalEvent {
  crossed: boolean;
  side: "left" | "right";
  frame_index: number;
  timestamp_ms: number;
  ball_pitch_xy: [number, number];
  depth_crossed_cm: number;
  confidence: number;
  explanation: string;
}

export interface TimelineEntry {
  frame_index: number;
  timestamp_ms: number;
  player_count: number;
  has_ball: boolean;
  ball_interpolated: boolean;
  homography_conf: number;
  homography_source: string;
  scene_cut: boolean;
}

export interface AnalysisSummary {
  clip_id: string;
  metadata: {
    width: number;
    height: number;
    fps: number;
    frame_count: number;
    duration_sec: number;
    codec: string;
  };
  stride: number;
  processed_frames: number;
  elapsed_sec: number;
  calibrated_frame_ratio: number;
  team_swatches: Record<string, string>;
  pass_candidates: PassCandidate[];
  goal_events: GoalEvent[];
  scene_cuts: number[];
  timeline: TimelineEntry[];
}

export interface AttackerEvaluation {
  track_id: number;
  pitch_x: number;
  pitch_y: number;
  margin_m: number;
  margin_cm: number;
  verdict: string;
  is_offside: boolean;
  marginal: boolean;
  body_part: string;
  pose_confidence: number;
}

export interface OffsideResult {
  is_offside: boolean;
  verdict:
    | "OFFSIDE"
    | "ONSIDE"
    | "MARGINAL"
    | "IN_OWN_HALF"
    | "BEHIND_BALL"
    | "RESTART_EXEMPT"
    | "LOW_CONFIDENCE";
  marginal: boolean;
  margin_m: number;
  margin_cm: number;
  confidence: number;
  attacker_id: number | null;
  defender_id: number | null;
  offside_line_x_pitch: number | null;
  second_last_defender_x_pitch: number | null;
  reference_source: string;
  attacker_x_pitch: number | null;
  ball_x_pitch: number | null;
  goal_line_x_pitch: number;
  attack_direction: string;
  attacking_team?: string;
  defending_team?: string;
  restart_type: string;
  attacker_body_part: string;
  defender_body_part: string;
  margin_of_error_cm: number;
  uncertainty_breakdown?: Record<string, number>;
  margin_of_error_note: string;
  explanation: string;
  attacker_evaluations: AttackerEvaluation[];
  warnings: string[];
}

export interface RadarPlayer {
  track_id: number;
  team_id: string;
  role: string;
  pitch_x: number;
  pitch_y: number;
  body_part: string;
  pose_confidence: number;
  is_attacker: boolean;
}

export interface EvaluationPayload {
  frame_index: number;
  requested_frame: number;
  timestamp_ms: number;
  calibration: {
    calibrated: boolean;
    confidence: number;
    reprojection_error_m: number;
    source: string;
    homography: number[][] | null;
  };
  ball_pitch: [number, number] | null;
  radar_players: RadarPlayer[];
  offside: OffsideResult | null;
  team_swatches: Record<string, string>;
  annotated_image_data_url?: string;
}

export interface JobState {
  job_id: string;
  clip_id: string;
  kind: "analyze" | "export";
  status: "queued" | "running" | "done" | "error";
  stage: string;
  progress: number;
  message: string;
  meta: Record<string, number>;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

export interface RenderOptions {
  theme: "monochrome" | "broadcast";
  show_boxes: boolean;
  show_tracks: boolean;
  show_pose: boolean;
  show_minimap: boolean;
  show_pitch_mesh: boolean;
  show_offside_zone: boolean;
  show_zoom_inset: boolean;
  show_decision_card: boolean;
  show_header: boolean;
  show_ball_reticle: boolean;
}

export interface HealthResponse {
  status: string;
  device: string;
  models: Record<
    string,
    { filename: string; description: string; available: boolean; size_mb: number }
  >;
}

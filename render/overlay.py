"""Broadcast-style monochrome SaaS VAR overlay and visualization engine.

Renders sleek matte-black & crisp-white hairline telemetry graphics:
  - Corner-bracket player markers with distinct team shapes/fills (colorblind-safe)
  - FIFA Law 11 pose skeleton (scoring parts solid, arms dimmed)
  - Vertical drop-lines from furthest scoring body part to the grass plane
  - Perspective-projected pitch-plane offside line + optional offside zone shading
  - Pitch calibration wireframe mesh (for verifying homography alignment)
  - Zoomed duel magnifier inset (PiP)
  - Monochrome 2D top-down tactical radar minimap
  - Minimalist SaaS verdict card with dynamic uncertainty tolerance
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import PitchConfig, RenderConfig
from detection.detector import (
    DetectedObject,
    FrameDetections,
    LAW11_SCORING_KEYPOINTS,
    POSE_SKELETON_EDGES,
)

# High-contrast monochrome defaults (BGR)
MONO_COLORS = {
    "team_a": (255, 255, 255),      # Pure White
    "team_b": (26, 26, 30),         # Deep Obsidian (drawn with crisp white rim)
    "referee": (175, 175, 185),     # Silver
    "goalkeeper": (232, 232, 236),  # Off-white pearl
    "unclassified": (140, 140, 150),
}

BROADCAST_COLORS = {
    "team_a": (60, 60, 240),
    "team_b": (245, 150, 50),
    "referee": (65, 220, 85),
    "goalkeeper": (30, 220, 245),
    "unclassified": (170, 170, 175),
}


def _safe_project_segment(
    homography: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    frame_shape: Tuple[int, int],
    samples: int = 36,
) -> List[Tuple[int, int]]:
    try:
        h_inv = np.linalg.inv(homography.astype(np.float64))
    except np.linalg.LinAlgError:
        return []
    xs = np.linspace(p1[0], p2[0], samples)
    ys = np.linspace(p1[1], p2[1], samples)
    hom = np.stack([xs, ys, np.ones(samples)], axis=1) @ h_inv.T
    h, w = frame_shape[:2]
    pad = max(w, h) * 2
    pts: List[Tuple[int, int]] = []
    for xh, yh, wh in hom:
        if wh <= 1e-4:
            continue
        u, v = xh / wh, yh / wh
        if np.isfinite(u) and np.isfinite(v) and -pad <= u <= w + pad and -pad <= v <= h + pad:
            pts.append((int(round(u)), int(round(v))))
    return pts


def _draw_dashed_polyline(
    frame: np.ndarray,
    pts: List[Tuple[int, int]],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 12,
    gap_px: int = 8,
) -> None:
    if len(pts) < 2:
        return
    accum = 0.0
    drawing = True
    for i in range(1, len(pts)):
        p1 = np.array(pts[i - 1], dtype=np.float64)
        p2 = np.array(pts[i], dtype=np.float64)
        seg_len = float(np.linalg.norm(p2 - p1))
        if seg_len < 1e-3:
            continue
        direction = (p2 - p1) / seg_len
        pos = 0.0
        while pos < seg_len:
            limit = dash_px if drawing else gap_px
            step = min(seg_len - pos, limit - accum)
            if drawing:
                a = p1 + direction * pos
                b = p1 + direction * (pos + step)
                cv2.line(
                    frame,
                    (int(round(a[0])), int(round(a[1]))),
                    (int(round(b[0])), int(round(b[1]))),
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            pos += step
            accum += step
            if accum >= limit - 1e-3:
                accum = 0.0
                drawing = not drawing


class VAROverlayRenderer:
    """Renders monochrome editorial SaaS or broadcast-accent VAR graphics onto frames."""

    def __init__(
        self,
        render_config: Optional[RenderConfig] = None,
        pitch_config: Optional[PitchConfig] = None,
    ):
        self.config = render_config or RenderConfig()
        self.pitch_config = pitch_config or PitchConfig()

    def _palette(self) -> Dict[str, Tuple[int, int, int]]:
        return MONO_COLORS if self.config.theme == "monochrome" else BROADCAST_COLORS

    def _verdict_accent(self, verdict: str, is_offside: bool) -> Tuple[int, int, int]:
        if self.config.theme == "monochrome":
            if is_offside or verdict == "OFFSIDE":
                return (255, 255, 255)
            if verdict == "MARGINAL":
                return (215, 215, 222)
            return (245, 245, 248)
        if is_offside or verdict == "OFFSIDE":
            return self.config.accent_offside_color
        if verdict == "MARGINAL":
            return self.config.accent_marginal_color
        return self.config.accent_onside_color

    def draw_frame(
        self,
        frame: np.ndarray,
        detections: FrameDetections,
        trajectories: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        ball_trajectory: Optional[List[Tuple[float, float]]] = None,
        offside_result: Optional[dict] = None,
        homography: Optional[np.ndarray] = None,
        status_text: Optional[str] = None,
        show_minimap: Optional[bool] = None,
        calibration_confidence: Optional[float] = None,
        calibration_source: Optional[str] = None,
        team_swatches: Optional[Dict[str, Tuple[int, int, int]]] = None,
        pitch_keypoints: Optional[List[dict]] = None,
        freeze_badge: bool = False,
    ) -> np.ndarray:
        """Render all enabled VAR overlays on a single BGR frame."""
        output = frame.copy()
        h, w = output.shape[:2]
        use_minimap = self.config.show_minimap if show_minimap is None else show_minimap

        # 1. Optional pitch calibration wireframe mesh (verify alignment!)
        if self.config.show_pitch_mesh and homography is not None:
            self._draw_pitch_mesh(output, homography)
            if pitch_keypoints:
                self._draw_pitch_keypoints(output, pitch_keypoints)

        # 2. Offside zone shading + perspective reference lines (under players)
        if offside_result and homography is not None:
            if self.config.show_offside_zone:
                self._draw_offside_zone(output, offside_result, homography)
            self._draw_perspective_offside_line(output, offside_result, homography)

        # 3. Motion trails
        if self.config.show_tracks and trajectories:
            self._draw_trajectories(output, trajectories)
        if self.config.show_tracks and ball_trajectory:
            self._draw_ball_trajectory(output, ball_trajectory)

        # 4. Law 11 Pose skeletons (if computed)
        involved_ids = set()
        if offside_result:
            if offside_result.get("attacker_id") is not None:
                involved_ids.add(offside_result["attacker_id"])
            if offside_result.get("defender_id") is not None:
                involved_ids.add(offside_result["defender_id"])

        all_people = detections.all_people
        if self.config.show_pose:
            for person in all_people:
                if person.pose_keypoints:
                    highlight = person.track_id in involved_ids
                    self._draw_pose(output, person, highlight=highlight)

        # 5. Player boxes & role pills
        if self.config.show_boxes:
            for person in all_people:
                highlight = person.track_id in involved_ids
                self._draw_player(output, person, highlight=highlight, team_swatches=team_swatches)

        # 6. Vertical drop-lines from Law 11 scoring body part to grass plane
        if offside_result:
            self._draw_body_drop_lines(output, offside_result)

        # 7. Ball reticle
        if self.config.show_ball_reticle and detections.ball is not None:
            self._draw_ball(output, detections.ball)

        # 8. Magnifier zoom inset around the offside duel
        raw_ref = frame
        if offside_result and self.config.show_zoom_inset:
            self._draw_zoom_inset(output, raw_ref, offside_result)

        # 9. Top-down tactical minimap
        if use_minimap and homography is not None and w >= 560 and h >= 320:
            self._draw_minimap(output, detections, offside_result, homography)

        # 10. Header telemetry bar
        if self.config.show_header:
            self._draw_header(
                output,
                detections.frame_index,
                detections.timestamp_ms,
                status_text=status_text,
                calib_conf=calibration_confidence,
                calib_source=calibration_source,
                freeze_badge=freeze_badge,
            )

        # 11. Decision card
        if offside_result and self.config.show_decision_card:
            self._draw_decision_graphic(output, offside_result)

        return output

    def _draw_pitch_mesh(self, frame: np.ndarray, homography: np.ndarray) -> None:
        """Project standard FIFA pitch lines to verify calibration accuracy."""
        L = self.pitch_config.pitch_length
        W = self.pitch_config.pitch_width
        yc = W / 2.0
        pb_l = self.pitch_config.penalty_box_length
        pb_y1 = yc - self.pitch_config.penalty_box_width / 2.0
        pb_y2 = yc + self.pitch_config.penalty_box_width / 2.0
        gb_l = self.pitch_config.goal_box_length
        gb_y1 = yc - self.pitch_config.goal_box_width / 2.0
        gb_y2 = yc + self.pitch_config.goal_box_width / 2.0

        segs = [
            ((0, 0), (L, 0)), ((0, W), (L, W)), ((0, 0), (0, W)), ((L, 0), (L, W)),
            ((L / 2, 0), (L / 2, W)),
            ((0, pb_y1), (pb_l, pb_y1)), ((0, pb_y2), (pb_l, pb_y2)), ((pb_l, pb_y1), (pb_l, pb_y2)),
            ((L, pb_y1), (L - pb_l, pb_y1)), ((L, pb_y2), (L - pb_l, pb_y2)), ((L - pb_l, pb_y1), (L - pb_l, pb_y2)),
            ((0, gb_y1), (gb_l, gb_y1)), ((0, gb_y2), (gb_l, gb_y2)), ((gb_l, gb_y1), (gb_l, gb_y2)),
            ((L, gb_y1), (L - gb_l, gb_y1)), ((L, gb_y2), (L - gb_l, gb_y2)), ((L - gb_l, gb_y1), (L - gb_l, gb_y2)),
        ]
        overlay = frame.copy()
        col = (240, 240, 245) if self.config.theme == "monochrome" else (0, 255, 220)
        for p1, p2 in segs:
            pts = _safe_project_segment(homography, p1, p2, frame.shape, samples=28)
            if len(pts) >= 2:
                cv2.polylines(overlay, [np.array(pts, dtype=np.int32)], False, col, 1, cv2.LINE_AA)

        # Center circle
        angles = np.linspace(0, 2 * np.pi, 48)
        r = self.pitch_config.center_circle_radius
        c_pts = []
        try:
            h_inv = np.linalg.inv(homography.astype(np.float64))
            for a in angles:
                px, py = L / 2 + r * np.cos(a), yc + r * np.sin(a)
                v = h_inv @ np.array([px, py, 1.0])
                if v[2] > 1e-4:
                    u, vv = v[0] / v[2], v[1] / v[2]
                    if -500 <= u <= frame.shape[1] + 500 and -500 <= vv <= frame.shape[0] + 500:
                        c_pts.append((int(round(u)), int(round(vv))))
            if len(c_pts) >= 6:
                cv2.polylines(overlay, [np.array(c_pts, dtype=np.int32)], False, col, 1, cv2.LINE_AA)
        except np.linalg.LinAlgError:
            pass

        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def _draw_pitch_keypoints(self, frame: np.ndarray, keypoints: List[dict]) -> None:
        for kp in keypoints:
            xy = kp.get("image_xy")
            if not xy:
                continue
            cx, cy = int(round(xy[0])), int(round(xy[1]))
            cv2.circle(frame, (cx, cy), 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_offside_zone(
        self,
        frame: np.ndarray,
        offside_result: dict,
        homography: np.ndarray,
    ) -> None:
        """Shade the offside plane between the reference line and the attacking goal line."""
        ref_x = offside_result.get("offside_line_x_pitch")
        goal_x = offside_result.get("goal_line_x_pitch")
        if ref_x is None or goal_x is None:
            return
        L = self.pitch_config.pitch_length
        W = self.pitch_config.pitch_width
        dir_mode = offside_result.get("attack_direction", "right")
        # Shade a sleek 6m strip beyond the offside line (toward goal) so pitch stays crisp
        band_depth = 6.0 if dir_mode == "right" else -6.0
        end_x = float(np.clip(ref_x + band_depth, 0.0, L))
        if abs(end_x - ref_x) < 0.2:
            return

        edge_a = _safe_project_segment(homography, (ref_x, 0.0), (ref_x, W), frame.shape, 24)
        edge_b = _safe_project_segment(homography, (end_x, W), (end_x, 0.0), frame.shape, 24)
        poly_pts = edge_a + edge_b
        if len(poly_pts) < 4:
            return

        is_off = offside_result.get("is_offside", False)
        verdict = offside_result.get("verdict", "ONSIDE")
        if self.config.theme == "monochrome":
            tint = (255, 255, 255) if is_off else (180, 180, 185)
            alpha = 0.14 if is_off else 0.08
        else:
            tint = self._verdict_accent(verdict, is_off)
            alpha = 0.16

        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.array(poly_pts, dtype=np.int32)], tint)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def _draw_perspective_offside_line(
        self,
        frame: np.ndarray,
        offside_result: dict,
        homography: np.ndarray,
    ) -> None:
        """Draw the effective offside reference line (and attacker comparison line)."""
        W = self.pitch_config.pitch_width
        ref_x = offside_result.get("offside_line_x_pitch")
        att_x = offside_result.get("attacker_x_pitch")
        is_off = offside_result.get("is_offside", False)
        verdict = offside_result.get("verdict", "ONSIDE")

        if ref_x is not None:
            pts_ref = _safe_project_segment(homography, (ref_x, 0.0), (ref_x, W), frame.shape, 40)
            if len(pts_ref) >= 2:
                # Black backing hairline ensures crisp legibility over bright lines or grass
                arr = np.array(pts_ref, dtype=np.int32)
                cv2.polylines(frame, [arr], False, (10, 10, 12), 5, cv2.LINE_AA)
                ref_col = self._verdict_accent(verdict, is_off)
                if self.config.theme == "monochrome":
                    cv2.polylines(frame, [arr], False, (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    cv2.polylines(frame, [arr], False, ref_col, 2, cv2.LINE_AA)

        # Secondary dashed comparison line at the evaluated attacker's scoring point
        if att_x is not None and ref_x is not None and abs(att_x - ref_x) >= 0.04:
            pts_att = _safe_project_segment(homography, (att_x, 0.0), (att_x, W), frame.shape, 40)
            if len(pts_att) >= 2:
                dash_col = (210, 210, 218) if self.config.theme == "monochrome" else (255, 255, 255)
                _draw_dashed_polyline(frame, pts_att, (15, 15, 18), thickness=4, dash_px=12, gap_px=10)
                _draw_dashed_polyline(frame, pts_att, dash_col, thickness=2, dash_px=12, gap_px=10)

    def _draw_body_drop_lines(self, frame: np.ndarray, offside_result: dict) -> None:
        """Draw crisp vertical projection lines from furthest legal body part to grass."""
        for key, label, col in (
            ("defender_drop_px", "DEF", (190, 190, 198)),
            ("attacker_drop_px", "ATT", (255, 255, 255)),
        ):
            seg = offside_result.get(key)
            if not seg or len(seg) != 2:
                continue
            p_top = (int(round(seg[0][0])), int(round(seg[0][1])))
            p_bot = (int(round(seg[1][0])), int(round(seg[1][1])))
            if abs(p_top[1] - p_bot[1]) >= 4:
                _draw_dashed_polyline(frame, [p_top, p_bot], (10, 10, 12), thickness=3, dash_px=5, gap_px=4)
                _draw_dashed_polyline(frame, [p_top, p_bot], col, thickness=1, dash_px=5, gap_px=4)
            # Body part anchor & grass contact reticle
            cv2.circle(frame, p_top, 4, (10, 10, 12), -1, cv2.LINE_AA)
            cv2.circle(frame, p_top, 3, col, -1, cv2.LINE_AA)
            cv2.circle(frame, p_bot, 5, (10, 10, 12), 2, cv2.LINE_AA)
            cv2.circle(frame, p_bot, 4, col, 1, cv2.LINE_AA)

    def _draw_pose(self, frame: np.ndarray, player: DetectedObject, highlight: bool = False) -> None:
        kps = player.pose_keypoints
        if not kps or len(kps) < 17:
            return
        scoring_set = set(LAW11_SCORING_KEYPOINTS)
        for a, b in POSE_SKELETON_EDGES:
            ka, kb = kps[a], kps[b]
            if ka[2] < 0.28 or kb[2] < 0.28:
                continue
            pa = (int(round(ka[0])), int(round(ka[1])))
            pb = (int(round(kb[0])), int(round(kb[1])))
            is_legal_edge = (a in scoring_set) and (b in scoring_set)
            if is_legal_edge:
                col = (255, 255, 255) if highlight else (215, 215, 222)
                cv2.line(frame, pa, pb, col, 2 if highlight else 1, cv2.LINE_AA)
            else:
                # Arms/wrists dimmed & dashed to visualize Law 11 exclusion
                _draw_dashed_polyline(frame, [pa, pb], (120, 120, 128), thickness=1, dash_px=4, gap_px=4)
        for idx, (kx, ky, kc) in enumerate(kps):
            if kc < 0.30 or idx not in scoring_set:
                continue
            cv2.circle(frame, (int(round(kx)), int(round(ky))), 2 if highlight else 1, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_player(
        self,
        frame: np.ndarray,
        player: DetectedObject,
        highlight: bool = False,
        team_swatches: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> None:
        x1, y1, x2, y2 = map(int, player.bbox)
        team_id = player.team_id or "unclassified"
        palette = self._palette()
        color = palette.get(team_id, (160, 160, 165))
        rim_color = (255, 255, 255) if (self.config.theme == "monochrome" and team_id == "team_b") else color

        line_len = max(7, int(min(player.width, player.height) * 0.22))
        thickness = 2 if highlight else 1

        # Crisp black halo under white corner brackets for contrast on bright jerseys
        for dx1, dy1, dx2, dy2 in (
            (x1, y1, x1 + line_len, y1), (x1, y1, x1, y1 + line_len),
            (x2, y1, x2 - line_len, y1), (x2, y1, x2, y1 + line_len),
            (x1, y2, x1 + line_len, y2), (x1, y2, x1, y2 - line_len),
            (x2, y2, x2 - line_len, y2), (x2, y2, x2, y2 - line_len),
        ):
            cv2.line(frame, (dx1, dy1), (dx2, dy2), (10, 10, 12), thickness + 2, cv2.LINE_AA)
            cv2.line(frame, (dx1, dy1), (dx2, dy2), rim_color, thickness, cv2.LINE_AA)

        # Ground contact ellipse (filled vs outlined distinguishes teams cleanly even in B&W!)
        fx, fy = int(round(player.bottom_center[0])), int(round(player.bottom_center[1]))
        axes = (max(6, int(player.width * 0.32)), max(3, int(player.width * 0.11)))
        cv2.ellipse(frame, (fx, fy), axes, 0, 0, 360, (10, 10, 12), 3 if highlight else 2, cv2.LINE_AA)
        cv2.ellipse(frame, (fx, fy), axes, 0, 0, 360, rim_color, 2 if highlight else 1, cv2.LINE_AA)

        # Minimalist label tag
        tag_map = {"team_a": "A", "team_b": "B", "goalkeeper": "GK", "referee": "REF", "unclassified": "·"}
        tag = tag_map.get(team_id, "·")
        label = f"{tag} {player.track_id}" if player.track_id is not None else tag

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.38 if not highlight else 0.44
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        px1 = max(0, x1)
        py1 = max(0, y1 - th - 9)
        px2 = min(frame.shape[1] - 1, px1 + tw + 12)
        py2 = py1 + th + 6

        bg = (255, 255, 255) if (highlight or (self.config.theme == "monochrome" and team_id == "team_a")) else (14, 14, 16)
        fg = (10, 10, 12) if bg == (255, 255, 255) else (245, 245, 248)
        border = (255, 255, 255) if team_id in ("team_a", "team_b") or highlight else (120, 120, 128)
        cv2.rectangle(frame, (px1, py1), (px2, py2), bg, -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), border, 1)

        # Optional subtle jersey swatch pip inside tag when kit colors detected
        if team_swatches and team_id in team_swatches and self.config.theme == "broadcast":
            cv2.circle(frame, (px1 + 5, (py1 + py2) // 2), 2, team_swatches[team_id], -1, cv2.LINE_AA)

        cv2.putText(frame, label, (px1 + 6, py2 - 4), font, scale, fg, 1, cv2.LINE_AA)

    def _draw_ball(self, frame: np.ndarray, ball: DetectedObject) -> None:
        cx, cy = int(round(ball.center[0])), int(round(ball.center[1]))
        radius = max(7, int(round(max(ball.width, ball.height) * 0.65)))
        col = (240, 240, 245) if not ball.interpolated else (175, 175, 185)
        cv2.circle(frame, (cx, cy), radius + 3, (10, 10, 12), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius + 2, col, 1, cv2.LINE_AA)
        tick = 5
        cv2.line(frame, (cx - radius - tick, cy), (cx - radius, cy), col, 1, cv2.LINE_AA)
        cv2.line(frame, (cx + radius, cy), (cx + radius + tick, cy), col, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - radius - tick), (cx, cy - radius), col, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + radius), (cx, cy + radius + tick), col, 1, cv2.LINE_AA)
        if ball.interpolated:
            cv2.putText(frame, "EST", (cx + radius + 5, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (220, 220, 225), 1, cv2.LINE_AA)

    def _draw_trajectories(self, frame: np.ndarray, trajectories: Dict[int, List[Tuple[float, float]]]) -> None:
        for _, pts in trajectories.items():
            if len(pts) < 2:
                continue
            step_start = max(1, len(pts) - 24)
            for i in range(step_start, len(pts)):
                ratio = (i - step_start + 1) / max(1, len(pts) - step_start)
                v = int(120 + 115 * ratio)
                p1 = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                p2 = (int(round(pts[i][0])), int(round(pts[i][1])))
                cv2.line(frame, p1, p2, (v, v, v), 1, cv2.LINE_AA)

    def _draw_ball_trajectory(self, frame: np.ndarray, ball_trajectory: List[Tuple[float, float]]) -> None:
        if len(ball_trajectory) < 2:
            return
        recent = ball_trajectory[-28:]
        for i in range(1, len(recent)):
            p1 = (int(round(recent[i - 1][0])), int(round(recent[i - 1][1])))
            p2 = (int(round(recent[i][0])), int(round(recent[i][1])))
            cv2.line(frame, p1, p2, (12, 12, 14), 3, cv2.LINE_AA)
            cv2.line(frame, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_zoom_inset(self, frame: np.ndarray, raw_frame: np.ndarray, offside_result: dict) -> None:
        """Render a crisp 2.2x magnifier inset centered on the attacker/defender duel."""
        h, w = frame.shape[:2]
        if w < 640 or h < 380:
            return
        att_seg = offside_result.get("attacker_drop_px")
        def_seg = offside_result.get("defender_drop_px")
        pts = []
        if att_seg:
            pts.extend(att_seg)
        if def_seg:
            pts.extend(def_seg)
        if not pts:
            return
        cx = float(np.mean([p[0] for p in pts]))
        cy = float(np.mean([p[1] for p in pts]))
        size = min(self.config.zoom_inset_size, int(min(w, h) * 0.30))
        half_src = int(round(size * 0.45))

        x1 = int(np.clip(round(cx) - half_src, 0, max(0, w - 2 * half_src)))
        y1 = int(np.clip(round(cy) - half_src, 0, max(0, h - 2 * half_src)))
        x2 = min(w, x1 + 2 * half_src)
        y2 = min(h, y1 + 2 * half_src)
        crop = frame[y1:y2, x1:x2]
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            return
        zoom = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)

        # Place in top-left just under the header bar
        ox, oy = 14, 48
        if oy + size + 20 > h:
            return
        cv2.rectangle(frame, (ox - 1, oy - 1), (ox + size + 1, oy + size + 18), (12, 12, 14), -1)
        frame[oy + 18 : oy + 18 + size, ox : ox + size] = zoom
        cv2.rectangle(frame, (ox, oy), (ox + size, oy + 18 + size), (255, 255, 255), 1)
        cv2.putText(frame, "MAGNIFIER 2.2X", (ox + 6, oy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 235, 240), 1, cv2.LINE_AA)

    def _draw_header(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_ms: float,
        status_text: Optional[str] = None,
        calib_conf: Optional[float] = None,
        calib_source: Optional[str] = None,
        freeze_badge: bool = False,
    ) -> None:
        h, w = frame.shape[:2]
        banner_h = 34
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (10, 10, 12), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.line(frame, (0, banner_h), (w, banner_h), (65, 65, 72), 1)

        # Monochrome PYVAR mark
        cv2.rectangle(frame, (12, 7), (78, 27), (255, 255, 255), -1)
        cv2.putText(frame, "PYVAR", (18, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 12), 1, cv2.LINE_AA)

        sec = timestamp_ms / 1000.0
        time_str = f"{int(sec // 60):02d}:{sec % 60:05.2f}"
        info = f"F{frame_index:05d}   {time_str}"
        if freeze_badge:
            info += "   [FREEZE]"
        cv2.putText(frame, info, (92, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 226), 1, cv2.LINE_AA)

        right_parts = []
        if calib_conf is not None and calib_conf > 0:
            src_tag = (calib_source or "CAL").upper().replace("_", " ")
            right_parts.append(f"{src_tag} {int(round(calib_conf * 100))}%")
        if status_text:
            right_parts.append(status_text)
        right_text = "   |   ".join(right_parts) if right_parts else "TRACKING"
        (tw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(frame, right_text, (max(260, w - tw - 14), 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 248), 1, cv2.LINE_AA)

    def _draw_decision_graphic(self, frame: np.ndarray, offside_result: dict) -> None:
        h, w = frame.shape[:2]
        verdict = str(offside_result.get("verdict", "ONSIDE")).upper().replace("_", " ")
        is_off = bool(offside_result.get("is_offside", False))
        margin_m = float(offside_result.get("margin_m", 0.0))
        err_cm = float(offside_result.get("margin_of_error_cm", 5.0))
        att_id = offside_result.get("attacker_id", "—")
        def_id = offside_result.get("defender_id", "—")
        att_part = str(offside_result.get("attacker_body_part", "foot")).upper()

        card_w = min(w - 28, 520)
        card_h = 84
        cx = w // 2
        x1 = cx - card_w // 2
        x2 = x1 + card_w
        y2 = h - 14
        y1 = y2 - card_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 10, 12), -1)
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)

        # Left verdict block: crisp white invert for OFFSIDE, obsidian+hairline for ONSIDE/OTHER
        badge_w = min(155, card_w // 3)
        if self.config.theme == "monochrome":
            b_bg = (255, 255, 255) if is_off else (28, 28, 32)
            b_fg = (10, 10, 12) if is_off else (255, 255, 255)
            border_col = (255, 255, 255)
        else:
            b_bg = self._verdict_accent(verdict, is_off)
            b_fg = (10, 10, 12) if verdict == "MARGINAL" else (255, 255, 255)
            border_col = b_bg

        cv2.rectangle(frame, (x1, y1), (x1 + badge_w, y2), b_bg, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 1)

        v_scale = 0.60 if len(verdict) <= 8 else 0.43
        (vw, vh), _ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, v_scale, 2)
        cv2.putText(
            frame,
            verdict,
            (x1 + (badge_w - vw) // 2, y1 + (card_h + vh) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            v_scale,
            b_fg,
            2,
            cv2.LINE_AA,
        )

        tx = x1 + badge_w + 16
        margin_cm = margin_m * 100.0
        cv2.putText(
            frame,
            f"MARGIN  {margin_m:+.2f} m  ({margin_cm:+.1f} cm)",
            (tx, y1 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        att_label = f"#{att_id}" if isinstance(att_id, int) and att_id >= 0 else "N/A"
        def_label = f"#{def_id}" if isinstance(def_id, int) and def_id >= 0 else "N/A"
        cv2.putText(
            frame,
            f"ATT {att_label} ({att_part})   |   2ND-LAST DEF {def_label}",
            (tx, y1 + 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (205, 205, 212),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"ASSISTIVE ESTIMATE  |  TOLERANCE +/-{err_cm:.1f} CM (SINGLE-CAMERA)",
            (tx, y1 + 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (145, 145, 154),
            1,
            cv2.LINE_AA,
        )

    def _draw_minimap(
        self,
        frame: np.ndarray,
        detections: FrameDetections,
        offside_result: Optional[dict],
        homography: np.ndarray,
    ) -> None:
        h_frame, w_frame = frame.shape[:2]
        mw = min(self.config.minimap_width, int(w_frame * 0.30))
        mh = int(round(mw * (self.pitch_config.pitch_width / self.pitch_config.pitch_length)))
        if mw < 140 or mh < 90:
            return

        if self.config.theme == "monochrome":
            bg_col = (14, 14, 16)
            line_col = (195, 195, 202)
        else:
            bg_col = (24, 58, 30)
            line_col = (235, 235, 238)

        minimap = np.full((mh, mw, 3), bg_col, dtype=np.uint8)
        margin = 10
        pw = mw - 2 * margin
        ph = mh - 2 * margin
        L = self.pitch_config.pitch_length
        W = self.pitch_config.pitch_width
        sx = pw / L
        sy = ph / W

        def p2m(px: float, py: float) -> Tuple[int, int]:
            return (
                int(np.clip(round(margin + px * sx), 1, mw - 2)),
                int(np.clip(round(margin + py * sy), 1, mh - 2)),
            )

        cv2.rectangle(minimap, p2m(0, 0), p2m(L, W), line_col, 1)
        cv2.line(minimap, p2m(L / 2, 0), p2m(L / 2, W), line_col, 1)
        cv2.circle(minimap, p2m(L / 2, W / 2), int(round(9.15 * sx)), line_col, 1, cv2.LINE_AA)
        pb_l = self.pitch_config.penalty_box_length
        pb_y1 = (W - self.pitch_config.penalty_box_width) / 2.0
        pb_y2 = pb_y1 + self.pitch_config.penalty_box_width
        cv2.rectangle(minimap, p2m(0, pb_y1), p2m(pb_l, pb_y2), line_col, 1)
        cv2.rectangle(minimap, p2m(L - pb_l, pb_y1), p2m(L, pb_y2), line_col, 1)

        # Offside reference line + uncertainty band
        if offside_result and offside_result.get("offside_line_x_pitch") is not None:
            ox = float(offside_result["offside_line_x_pitch"])
            is_off = bool(offside_result.get("is_offside", False))
            ocol = (255, 255, 255) if self.config.theme == "monochrome" else self._verdict_accent(offside_result.get("verdict", ""), is_off)
            cv2.line(minimap, p2m(ox, 0), p2m(ox, W), ocol, 2)

        # Plot people
        people = detections.all_people
        if people:
            src = np.array([p.ground_anchor() for p in people], dtype=np.float32).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(src, homography.astype(np.float64))
            for idx, p in enumerate(people):
                px, py = float(dst[idx, 0, 0]), float(dst[idx, 0, 1])
                if -2 <= px <= L + 2 and -2 <= py <= W + 2:
                    pt = p2m(px, py)
                    tid = p.team_id or "unclassified"
                    if self.config.theme == "monochrome":
                        if tid == "team_a":
                            cv2.circle(minimap, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
                        elif tid == "team_b":
                            cv2.circle(minimap, pt, 4, (22, 22, 26), -1, cv2.LINE_AA)
                            cv2.circle(minimap, pt, 4, (255, 255, 255), 1, cv2.LINE_AA)
                        elif tid == "goalkeeper":
                            d = np.array([[pt[0], pt[1] - 5], [pt[0] + 5, pt[1]], [pt[0], pt[1] + 5], [pt[0] - 5, pt[1]]], dtype=np.int32)
                            cv2.fillPoly(minimap, [d], (235, 235, 240))
                        else:
                            cv2.rectangle(minimap, (pt[0] - 2, pt[1] - 2), (pt[0] + 2, pt[1] + 2), (165, 165, 175), -1)
                    else:
                        c = self._palette().get(tid, (200, 200, 200))
                        cv2.circle(minimap, pt, 4, c, -1, cv2.LINE_AA)
                        cv2.circle(minimap, pt, 4, (0, 0, 0), 1, cv2.LINE_AA)

        # Plot ball
        if detections.ball is not None:
            bp = np.array([[detections.ball.center]], dtype=np.float32)
            bd = cv2.perspectiveTransform(bp, homography.astype(np.float64))
            bx, by = float(bd[0, 0, 0]), float(bd[0, 0, 1])
            if -2 <= bx <= L + 2 and -2 <= by <= W + 2:
                bpt = p2m(bx, by)
                cv2.circle(minimap, bpt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(minimap, bpt, 4, (10, 10, 12), 1, cv2.LINE_AA)

        pos_x = w_frame - mw - 14
        pos_y = 48
        cv2.rectangle(frame, (pos_x - 1, pos_y - 1), (pos_x + mw + 1, pos_y + mh + 18), (10, 10, 12), -1)
        frame[pos_y + 18 : pos_y + 18 + mh, pos_x : pos_x + mw] = minimap
        cv2.rectangle(frame, (pos_x, pos_y), (pos_x + mw, pos_y + 18 + mh), (90, 90, 98), 1)
        cv2.putText(frame, "TACTICAL RADAR  105x68M", (pos_x + 6, pos_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (220, 220, 228), 1, cv2.LINE_AA)

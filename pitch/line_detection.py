"""Pitch line detection and vanishing point estimation for football broadcasts.

Uses adaptive morphological white-line extraction inside the grass mask so
lines stay visible across harsh stadium shadows, overcast lighting, and
mowed grass stripes. Computes horizontal/vertical vanishing points as a
geometric fallback when fewer than 4 pitch keypoints are visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import logging
import cv2
import numpy as np

from config import PitchConfig

logger = logging.getLogger("pyvar.pitch_lines")


@dataclass
class LineSegment:
    """Represents a 2D line segment in image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length(self) -> float:
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.y2 - self.y1, self.x2 - self.x1)))

    def to_homogeneous(self) -> np.ndarray:
        """Return normalized homogeneous line (a, b, c) with a*x + b*y + c = 0."""
        p1 = np.array([self.x1, self.y1, 1.0], dtype=np.float64)
        p2 = np.array([self.x2, self.y2, 1.0], dtype=np.float64)
        line = np.cross(p1, p2)
        norm = np.hypot(line[0], line[1])
        return line / norm if norm > 1e-9 else line

    def intersect(self, other: "LineSegment") -> Optional[Tuple[float, float]]:
        """Compute intersection point between two infinite lines containing these segments."""
        a1 = self.y2 - self.y1
        b1 = self.x1 - self.x2
        c1 = a1 * self.x1 + b1 * self.y1

        a2 = other.y2 - other.y1
        b2 = other.x1 - other.x2
        c2 = a2 * other.x1 + b2 * other.y1

        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-6:
            return None

        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        return float(x), float(y)


class PitchLineDetector:
    """Detects pitch lines, intersections, and vanishing points using OpenCV."""

    def __init__(self, config: Optional[PitchConfig] = None):
        self.config = config or PitchConfig()

    def get_grass_mask(self, frame: np.ndarray) -> np.ndarray:
        """Create a binary mask isolating the green grass playing surface."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array(self.config.grass_hsv_lower, dtype=np.uint8)
        upper = np.array(self.config.grass_hsv_upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        # Clean small noise while preserving pitch interior (including white lines inside grass)
        k_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        # Fill holes by retaining largest connected green contour (removes ad-boards/crowd!)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > frame.shape[0] * frame.shape[1] * 0.15:
                filled = np.zeros_like(mask)
                cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
                return filled
        return mask

    def get_white_line_mask(self, frame: np.ndarray) -> np.ndarray:
        """Extract white pitch markings using morphological top-hat (shadow-invariant)."""
        grass_mask = self.get_grass_mask(frame)
        # Erode slightly to stay clear of white ad boards on touchline border
        erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        interior = cv2.erode(grass_mask, erode_k, iterations=1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Top-hat highlights thin bright strokes (pitch lines) even in deep shadow!
        tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_k)
        _, th_mask = cv2.threshold(tophat, 22, 255, cv2.THRESH_BINARY)

        # Also combine with low-saturation check so bright yellow/orange kits aren't kept
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        low_sat = cv2.inRange(hsv, np.array([0, 0, 120]), np.array([180, 75, 255]))
        lines = cv2.bitwise_and(th_mask, low_sat)
        lines = cv2.bitwise_and(lines, interior)
        return lines

    def detect_lines(self, frame: np.ndarray) -> List[LineSegment]:
        """Detect white pitch line segments in the frame."""
        line_candidates = self.get_white_line_mask(frame)
        edges = cv2.Canny(line_candidates, 50, 150, apertureSize=3)
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=40,
            minLineLength=45,
            maxLineGap=25,
        )
        segments: List[LineSegment] = []
        if raw_lines is None:
            return segments
        for line in raw_lines:
            x1, y1, x2, y2 = line[0]
            segments.append(LineSegment(float(x1), float(y1), float(x2), float(y2)))
        return segments

    def find_line_intersections(
        self,
        lines: List[LineSegment],
        frame_shape: Tuple[int, int],
    ) -> List[Tuple[float, float]]:
        """Find intersections between non-parallel line segments within frame bounds."""
        h, w = frame_shape[:2]
        intersections: List[Tuple[float, float]] = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                l1, l2 = lines[i], lines[j]
                angle_diff = abs(l1.angle_deg - l2.angle_deg) % 180
                if 25.0 < angle_diff < 155.0:
                    pt = l1.intersect(l2)
                    if pt is not None:
                        x, y = pt
                        if 0 <= x < w and 0 <= y < h:
                            intersections.append((x, y))
        return intersections

    def estimate_vertical_vanishing_point(
        self,
        lines: List[LineSegment],
        frame_shape: Tuple[int, int],
    ) -> Optional[Tuple[float, float]]:
        """Estimate vanishing point of pitch cross-lines (goal line, halfway line, box front).

        Used as a fallback perspective anchor to draw parallel offside lines when
        fewer than 4 pitch landmarks are visible in a zoomed-in frame.
        """
        h, w = frame_shape[:2]
        # Cross-lines in a sideline broadcast view are angled steeply (roughly 35..145 deg)
        cross_lines = []
        for seg in lines:
            if seg.length < max(40.0, h * 0.08):
                continue
            ang = abs(seg.angle_deg) % 180.0
            if 35.0 <= ang <= 145.0:
                cross_lines.append(seg)
        if len(cross_lines) < 2:
            return None

        # Collect pairwise intersections that lie above or well away from frame center
        vp_candidates: List[Tuple[float, float]] = []
        for i in range(len(cross_lines)):
            for j in range(i + 1, len(cross_lines)):
                diff = abs(cross_lines[i].angle_deg - cross_lines[j].angle_deg) % 180.0
                if diff < 2.0 or diff > 45.0:
                    continue
                pt = cross_lines[i].intersect(cross_lines[j])
                if pt is not None and abs(pt[0]) < w * 10 and abs(pt[1]) < h * 15:
                    if pt[1] < 0 or pt[1] > h:
                        vp_candidates.append(pt)
        if not vp_candidates:
            return None

        xs = np.array([p[0] for p in vp_candidates], dtype=np.float64)
        ys = np.array([p[1] for p in vp_candidates], dtype=np.float64)
        return (float(np.median(xs)), float(np.median(ys)))

    def compute_line_alignment_score(
        self,
        frame: np.ndarray,
        img_to_pitch: np.ndarray,
    ) -> float:
        """Measure fraction of projected FIFA pitch lines landing on detected white pixels."""
        white_mask = self.get_white_line_mask(frame)
        # Dilate mask slightly for tolerance (~6px)
        dil = cv2.dilate(white_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        try:
            h_inv = np.linalg.inv(img_to_pitch.astype(np.float64))
        except np.linalg.LinAlgError:
            return 0.0

        h, w = frame.shape[:2]
        L = self.config.pitch_length
        W = self.config.pitch_width
        pb_l = self.config.penalty_box_length
        pb_y1 = (W - self.config.penalty_box_width) / 2.0
        pb_y2 = pb_y1 + self.config.penalty_box_width
        gb_l = self.config.goal_box_length
        gb_y1 = (W - self.config.goal_box_width) / 2.0
        gb_y2 = gb_y1 + self.config.goal_box_width

        segments = [
            ((0, 0), (L, 0)),
            ((0, W), (L, W)),
            ((0, 0), (0, W)),
            ((L, 0), (L, W)),
            ((L / 2, 0), (L / 2, W)),
            ((0, pb_y1), (pb_l, pb_y1)),
            ((0, pb_y2), (pb_l, pb_y2)),
            ((pb_l, pb_y1), (pb_l, pb_y2)),
            ((L, pb_y1), (L - pb_l, pb_y1)),
            ((L, pb_y2), (L - pb_l, pb_y2)),
            ((L - pb_l, pb_y1), (L - pb_l, pb_y2)),
            ((0, gb_y1), (gb_l, gb_y1)),
            ((0, gb_y2), (gb_l, gb_y2)),
            ((gb_l, gb_y1), (gb_l, gb_y2)),
            ((L, gb_y1), (L - gb_l, gb_y1)),
            ((L, gb_y2), (L - gb_l, gb_y2)),
            ((L - gb_l, gb_y1), (L - gb_l, gb_y2)),
        ]

        hits = 0
        total = 0
        for p1, p2 in segments:
            pts = np.linspace(p1, p2, 40)
            hom = np.hstack([pts, np.ones((len(pts), 1))]) @ h_inv.T
            valid = hom[:, 2] > 1e-4
            if not np.any(valid):
                continue
            uv = hom[valid, :2] / hom[valid, 2:3]
            for u, v in uv:
                iu, iv = int(round(u)), int(round(v))
                if 0 <= iu < w and 0 <= iv < h:
                    total += 1
                    if dil[iv, iu] > 0:
                        hits += 1
        return float(hits / total) if total >= 15 else 0.0

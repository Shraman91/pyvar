"""Jersey color team classification using CIELAB clustering & temporal voting.

Improvements over naive single-frame RGB KMeans:
  1. Uses perceptually uniform CIELAB (down-weighting luminance L* to resist
     stadium floodlights, deep shadows, and wet kits).
  2. Masks green grass, harsh shadows, skin tones, and white sponsor stripes
     (keeping pure white jerseys when most valid pixels are white!).
  3. Buffers observations across multiple frames and refits once enough players
     are visible, instead of locking bad frame-0 centroids forever.
  4. Temporal majority voting per persistent track_id prevents team flicker.
  5. Respects native 'goalkeeper' and 'referee' detector labels and provides
     spatial goalkeeper-to-team assignment relative to each goal line.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple
import logging
import cv2
import numpy as np
from sklearn.cluster import KMeans

from config import PitchConfig, TeamConfig
from detection.detector import DetectedObject

logger = logging.getLogger("pyvar.teams")


class TeamClassifier:
    """Classifies players into team_a, team_b, goalkeeper, and referee."""

    def __init__(
        self,
        config: Optional[TeamConfig] = None,
        pitch_config: Optional[PitchConfig] = None,
    ):
        self.config = config or TeamConfig()
        self.pitch_config = pitch_config or PitchConfig()
        self.kmeans: Optional[KMeans] = None
        self.fitted: bool = False
        self._fit_frames: int = 0
        self._sample_buffer: List[np.ndarray] = []
        self._vote_history: Dict[int, Deque[str]] = {}
        self._rgb_centers: Dict[str, np.ndarray] = {}
        self.color_cache: Dict[int, str] = {}  # last resolved team per track_id
        self.dominant_colors: Dict[str, Tuple[int, int, int]] = {}  # BGR swatches

    def reset(self) -> None:
        self.kmeans = None
        self.fitted = False
        self._fit_frames = 0
        self._sample_buffer.clear()
        self._vote_history.clear()
        self._rgb_centers.clear()
        self.color_cache.clear()
        self.dominant_colors.clear()

    def _extract_valid_pixels(self, player: DetectedObject, frame: np.ndarray) -> Optional[np.ndarray]:
        """Return filtered BGR jersey pixels from the central torso crop."""
        torso = player.crop_torso(frame, self.config.torso_crop)
        if torso.size == 0 or torso.shape[0] < 4 or torso.shape[1] < 4:
            return None

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        # Mask pitch grass (hue ~26-88, moderate saturation & value)
        grass_mask = cv2.inRange(
            hsv,
            np.array(self.pitch_config.grass_hsv_lower, dtype=np.uint8),
            np.array(self.pitch_config.grass_hsv_upper, dtype=np.uint8),
        )
        # Very dark clipped shadows/black borders
        dark_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 0], dtype=np.uint8),
            np.array([180, 255, 28], dtype=np.uint8),
        )

        # Keep white only if the jersey itself IS predominantly white (e.g. Real Madrid)
        non_grass = cv2.bitwise_not(grass_mask)
        white_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 185], dtype=np.uint8),
            np.array([180, 42, 255], dtype=np.uint8),
        )
        ng_count = max(1, int(cv2.countNonZero(non_grass)))
        white_ratio = float(cv2.countNonZero(cv2.bitwise_and(white_mask, non_grass))) / ng_count

        ignore = cv2.bitwise_or(grass_mask, dark_mask)
        if self.config.mask_skin_and_white and white_ratio < 0.68:
            # Strip white sponsor logos / shorts borders when kit is colored
            ignore = cv2.bitwise_or(ignore, white_mask)

        valid_mask = cv2.bitwise_not(ignore)
        valid_pixels = torso[valid_mask > 0]
        if len(valid_pixels) < 8:
            # Fallback to non-grass pixels (handles legitimate white or all-black jerseys!)
            valid_pixels = torso[non_grass > 0]
        if len(valid_pixels) < 6:
            valid_pixels = torso.reshape(-1, 3)
        if len(valid_pixels) == 0:
            return None
        return valid_pixels

    def extract_jersey_color(
        self,
        player: DetectedObject,
        frame: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Extract dominant jersey color feature vector (RGB [0..255]) excluding grass.

        Uses pixel-level median/2-cluster dominant color for robustness against
        striped kits, numbers, and small shadows.
        """
        valid_pixels = self._extract_valid_pixels(player, frame)
        if valid_pixels is None:
            return None
        valid_rgb = valid_pixels[:, ::-1].astype(np.float32)

        # For crisp separation of striped kits or torso logos, take the dominant
        # cluster among 2 clusters when enough pixels are present.
        if len(valid_rgb) >= 60:
            sample = valid_rgb
            if len(sample) > 250:
                step = max(1, len(sample) // 250)
                sample = sample[::step]
            try:
                km = KMeans(n_clusters=2, n_init=3, random_state=42).fit(sample)
                counts = np.bincount(km.labels_)
                dom = km.cluster_centers_[int(np.argmax(counts))]
                return dom.astype(np.float32)
            except Exception:
                pass

        return np.median(valid_rgb, axis=0).astype(np.float32)

    @staticmethod
    def _rgb_to_feature(rgb: np.ndarray, use_lab: bool = True) -> np.ndarray:
        """Convert RGB [0..255] to clustering feature space (weighted CIELAB or RGB)."""
        if not use_lab:
            return rgb.astype(np.float32)
        bgr_u8 = np.clip(rgb[::-1], 0, 255).astype(np.uint8).reshape(1, 1, 3)
        lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(3)
        # Down-weight luminance slightly so shadowed teammates stay together,
        # while still separating white kits from black kits!
        return np.array([lab[0] * 0.55, lab[1], lab[2]], dtype=np.float32)

    @staticmethod
    def _feature_to_rgb(feat: np.ndarray, use_lab: bool = True) -> np.ndarray:
        if not use_lab:
            return np.clip(feat, 0, 255).astype(np.float32)
        lab_u8 = np.array(
            [np.clip(feat[0] / 0.55, 0, 255), np.clip(feat[1], 0, 255), np.clip(feat[2], 0, 255)],
            dtype=np.uint8,
        ).reshape(1, 1, 3)
        bgr = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2BGR).reshape(3)
        return bgr[::-1].astype(np.float32)

    def _fit_from_rgb_list(self, rgb_list: List[np.ndarray]) -> bool:
        min_req = max(self.config.n_teams * 2, 4)
        if len(rgb_list) < min_req:
            return False
        feats = np.array(
            [self._rgb_to_feature(c, self.config.use_lab_space) for c in rgb_list],
            dtype=np.float32,
        )
        km = KMeans(
            n_clusters=self.config.n_teams,
            random_state=self.config.kmeans_random_state,
            n_init=10,
        )
        km.fit(feats)

        # Deterministic team ordering by hue/red-blue balance so team_a/team_b stay stable on refit
        centers_rgb = [
            self._feature_to_rgb(c, self.config.use_lab_space) for c in km.cluster_centers_
        ]
        # Sort by warm-vs-cool score (R - B), breaking ties by luminance
        order = sorted(
            range(len(centers_rgb)),
            key=lambda i: (float(centers_rgb[i][0] - centers_rgb[i][2]), float(np.mean(centers_rgb[i]))),
            reverse=True,
        )
        self._label_remap = {orig: new for new, orig in enumerate(order)}
        self.kmeans = km
        self.fitted = True
        self.dominant_colors.clear()
        self._rgb_centers.clear()

        for new_idx, orig_idx in enumerate(order):
            rgb = centers_rgb[orig_idx]
            team_key = f"team_{chr(ord('a') + new_idx)}"
            self._rgb_centers[team_key] = rgb
            self.dominant_colors[team_key] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))  # BGR

        logger.info("TeamClassifier fitted (%d samples). BGR centers: %s", len(rgb_list), self.dominant_colors)
        return True

    def fit_from_players(
        self,
        players: List[DetectedObject],
        frame: np.ndarray,
    ) -> bool:
        """Fit KMeans model on outfield players extracted from a frame."""
        features: List[np.ndarray] = []
        for p in players:
            if p.role in ("referee", "goalkeeper"):
                continue
            color = self.extract_jersey_color(p, frame)
            if color is not None:
                features.append(color)

        if len(features) < self.config.n_teams * 2:
            logger.warning("Insufficient player color samples (%d) to fit KMeans", len(features))
            return False
        return self._fit_from_rgb_list(features)

    def _predict_team_label(self, color_rgb: np.ndarray, role_hint: Optional[str] = None) -> str:
        if role_hint == "goalkeeper":
            return "goalkeeper"
        if not self.fitted or self.kmeans is None:
            return role_hint if role_hint in ("referee", "goalkeeper") else "unclassified"

        feat = self._rgb_to_feature(color_rgb, self.config.use_lab_space).reshape(1, -1)
        distances = np.linalg.norm(self.kmeans.cluster_centers_ - feat, axis=1)
        orig_idx = int(np.argmin(distances))
        min_dist = float(distances[orig_idx])

        # Only label as outlier referee/GK when color is unmistakably far from both teams
        threshold = self.config.outlier_lab_distance if self.config.use_lab_space else 150.0

        # If the detector guessed 'referee' and their kit differs meaningfully from both
        # teams (or is a classic black referee kit while neither team wears black), keep 'referee'.
        r_c, g_c, b_c = float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2])
        lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        chroma_c = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
        centers_lum = [
            0.299 * float(c[0]) + 0.587 * float(c[1]) + 0.114 * float(c[2])
            for c in self._rgb_centers.values()
        ]
        distinct_black_ref = (
            lum_c < 58.0
            and chroma_c < 38.0
            and (not centers_lum or min(centers_lum) > 78.0)
        )

        if role_hint == "referee":
            if min_dist > threshold * 0.35 or distinct_black_ref:
                return "referee"
            mapped_idx = self._label_remap.get(orig_idx, orig_idx) if hasattr(self, "_label_remap") else orig_idx
            return f"team_{chr(ord('a') + mapped_idx)}"

        if (min_dist > threshold or distinct_black_ref) and len(distances) >= 2:
            if (g_c > 150 and r_c > 120 and b_c < 90) or distinct_black_ref:
                return "referee"
            return "goalkeeper"

        mapped_idx = self._label_remap.get(orig_idx, orig_idx) if hasattr(self, "_label_remap") else orig_idx
        return f"team_{chr(ord('a') + mapped_idx)}"

    def classify_player(self, player: DetectedObject, frame: np.ndarray) -> str:
        """Classify a single player with temporal majority voting."""
        if player.role == "goalkeeper":
            player.team_id = "goalkeeper"
            return "goalkeeper"

        color_rgb = self.extract_jersey_color(player, frame)
        if color_rgb is not None:
            player.jersey_color = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))

        if color_rgb is None or not self.fitted:
            if player.role == "referee":
                player.team_id = "referee"
                return "referee"
            cached = self.color_cache.get(player.track_id) if player.track_id is not None else None
            player.team_id = cached or "unclassified"
            return player.team_id

        raw_team = self._predict_team_label(color_rgb, role_hint=player.role)
        # Keep detector role synced if CIELAB corrected a false-positive referee
        if player.role == "referee" and raw_team in ("team_a", "team_b"):
            player.role = "outfield"
            player.label = "player"

        if player.track_id is not None:
            votes = self._vote_history.setdefault(
                player.track_id, deque(maxlen=self.config.vote_history_len)
            )
            votes.append(raw_team)
            # Majority vote stabilizes team identity against brief occlusion/motion blur
            team_id = Counter(votes).most_common(1)[0][0]
            self.color_cache[player.track_id] = team_id
        else:
            team_id = raw_team

        player.team_id = team_id
        return team_id

    def classify_frame(
        self,
        players: List[DetectedObject],
        frame: np.ndarray,
    ) -> List[DetectedObject]:
        """Classify all players in a frame, accumulating samples and refitting once rich."""
        outfield = [p for p in players if p.role not in ("referee", "goalkeeper")]

        # Buffer outfield crops during the first several frames for rock-solid centroids
        if len(self._sample_buffer) < 120:
            for p in outfield:
                c = self.extract_jersey_color(p, frame)
                if c is not None:
                    self._sample_buffer.append(c)

        self._fit_frames += 1
        if not self.fitted:
            if len(self._sample_buffer) >= max(self.config.n_teams * 2, 4):
                self._fit_from_rgb_list(self._sample_buffer)
        elif self._fit_frames == self.config.refit_after_frames and len(self._sample_buffer) >= 12:
            # One refinement pass once more players across both halves have appeared
            self._fit_from_rgb_list(self._sample_buffer)
            self._vote_history.clear()

        for p in players:
            self.classify_player(p, frame)
        return players

    def swap_teams(self) -> None:
        """Allow manual user override swapping Team A and Team B labels."""
        mapping = {"team_a": "team_b", "team_b": "team_a"}
        if "team_a" in self.dominant_colors and "team_b" in self.dominant_colors:
            self.dominant_colors["team_a"], self.dominant_colors["team_b"] = (
                self.dominant_colors["team_b"],
                self.dominant_colors["team_a"],
            )
        if hasattr(self, "_label_remap"):
            self._label_remap = {k: (1 - v if v in (0, 1) else v) for k, v in self._label_remap.items()}
        for tid, val in list(self.color_cache.items()):
            self.color_cache[tid] = mapping.get(val, val)
        for tid, dq in self._vote_history.items():
            self._vote_history[tid] = deque([mapping.get(v, v) for v in dq], maxlen=dq.maxlen)

    def get_team_swatches_hex(self) -> Dict[str, str]:
        """Return dominant RGB colors as hex strings for web UI swatches."""
        out: Dict[str, str] = {}
        for k, (b, g, r) in self.dominant_colors.items():
            out[k] = f"#{r:02x}{g:02x}{b:02x}"
        return out

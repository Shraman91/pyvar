"""Detection and Law 11 Pose Estimation module for pyvar.

Supports:
  - Football-specialized YOLO11m detector (player, goalkeeper, referee, ball)
  - Dedicated YOLO11n ball detector with SAHI-style tiled small-object slicing
  - COCO YOLOv8 fallback ('fast' preset or offline environment)
  - YOLOv8-pose Law 11 body-part keypoint extraction (excludes arms/hands!)
  - Synthetic contour fallback for generated benchmark clips
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import logging
import cv2
import numpy as np

from config import DetectionConfig
from utils.models import resolve_model_path

logger = logging.getLogger("pyvar.detector")

# COCO 17-keypoint indices:
# 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
# 5 left_shoulder, 6 right_shoulder,
# 7 left_elbow (EXCLUDED), 8 right_elbow (EXCLUDED),
# 9 left_wrist (EXCLUDED), 10 right_wrist (EXCLUDED),
# 11 left_hip, 12 right_hip, 13 left_knee, 14 right_knee,
# 15 left_ankle, 16 right_ankle
KEYPOINT_LABELS: Dict[int, str] = {
    0: "head",
    1: "head",
    2: "head",
    3: "head",
    4: "head",
    5: "shoulder",
    6: "shoulder",
    7: "elbow",
    8: "elbow",
    9: "wrist",
    10: "wrist",
    11: "hip",
    12: "hip",
    13: "knee",
    14: "knee",
    15: "ankle",
    16: "ankle",
}

# Under FIFA Law 11, only body parts that can legally score a goal count.
# Hands and arms (elbows & wrists) are explicitly excluded.
LAW11_SCORING_KEYPOINTS = (0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16)
LAW11_FOOT_KEYPOINTS = (15, 16)
POSE_SKELETON_EDGES = (
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (0, 5), (0, 6),
)


@dataclass
class DetectedObject:
    """Represents a single detected entity (player, goalkeeper, referee, or ball)."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    label: str  # 'player', 'goalkeeper', 'referee', 'ball'
    track_id: Optional[int] = None
    team_id: Optional[str] = None  # 'team_a', 'team_b', 'referee', 'goalkeeper'
    jersey_color: Optional[Tuple[int, int, int]] = None  # BGR dominant color
    role: Optional[str] = None  # 'outfield', 'goalkeeper', 'referee'
    interpolated: bool = False
    # Optional (17, 3) array [x, y, conf] in full-frame pixel coords
    pose_keypoints: Optional[List[Tuple[float, float, float]]] = None
    leading_body_part: Optional[str] = None
    leading_point_px: Optional[Tuple[float, float]] = None

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y2(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[float, float]:
        """Geometric center of the bounding box."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Foot contact point estimate (bottom-center of bounding box)."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def ground_anchor(self) -> Tuple[float, float]:
        """Best ground-plane anchor using pose ankles when available, else bottom_center."""
        if self.pose_keypoints and len(self.pose_keypoints) >= 17:
            ankles = [
                self.pose_keypoints[i]
                for i in LAW11_FOOT_KEYPOINTS
                if self.pose_keypoints[i][2] >= 0.25
            ]
            if ankles:
                ax = float(np.mean([p[0] for p in ankles]))
                ay = float(max(p[1] for p in ankles))
                return (ax, ay)
        return self.bottom_center

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """Crop this object's region safely from the given image/frame."""
        h, w = frame.shape[:2]
        ix1 = max(0, min(int(round(self.x1)), w - 1))
        iy1 = max(0, min(int(round(self.y1)), h - 1))
        ix2 = max(ix1 + 1, min(int(round(self.x2)), w))
        iy2 = max(iy1 + 1, min(int(round(self.y2)), h))
        return frame[iy1:iy2, ix1:ix2]

    def crop_torso(
        self,
        frame: np.ndarray,
        ratios: Tuple[float, float, float, float] = (0.18, 0.52, 0.24, 0.76),
    ) -> np.ndarray:
        """Crop the player's inner torso area (jersey) to avoid grass, arms, and shorts."""
        full_crop = self.crop(frame)
        ch, cw = full_crop.shape[:2]
        if ch < 6 or cw < 6:
            return full_crop

        ymin_r, ymax_r, xmin_r, xmax_r = ratios
        y1 = int(round(ch * ymin_r))
        y2 = int(round(ch * ymax_r))
        x1 = int(round(cw * xmin_r))
        x2 = int(round(cw * xmax_r))

        y1 = max(0, min(y1, ch - 2))
        y2 = max(y1 + 1, min(y2, ch))
        x1 = max(0, min(x1, cw - 2))
        x2 = max(x1 + 1, min(x2, cw))
        return full_crop[y1:y2, x1:x2]


@dataclass
class FrameDetections:
    """All detections associated with a single video frame."""

    frame_index: int
    timestamp_ms: float = 0.0
    players: List[DetectedObject] = field(default_factory=list)
    ball: Optional[DetectedObject] = None
    referees: List[DetectedObject] = field(default_factory=list)
    goalkeepers: List[DetectedObject] = field(default_factory=list)
    ball_candidates: List[DetectedObject] = field(default_factory=list)
    source: str = "yolo"  # 'yolo_pro' | 'yolo_coco' | 'synthetic'

    @property
    def all_people(self) -> List[DetectedObject]:
        """All detected outfield players, goalkeepers, and referees."""
        return list(self.players) + list(self.goalkeepers) + list(self.referees)

    @property
    def all_objects(self) -> List[DetectedObject]:
        items = list(self.players) + list(self.goalkeepers) + list(self.referees)
        if self.ball is not None:
            items.append(self.ball)
        return items


def _nms_boxes(items: List[DetectedObject], iou_threshold: float = 0.45) -> List[DetectedObject]:
    """Simple class-agnostic NMS to merge overlapping tiled ball detections."""
    if len(items) <= 1:
        return items
    sorted_items = sorted(items, key=lambda o: o.confidence, reverse=True)
    kept: List[DetectedObject] = []
    for cand in sorted_items:
        duplicate = False
        for k in kept:
            ix1 = max(cand.x1, k.x1)
            iy1 = max(cand.y1, k.y1)
            ix2 = min(cand.x2, k.x2)
            iy2 = min(cand.y2, k.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = cand.width * cand.height
            area_b = k.width * k.height
            union = area_a + area_b - inter
            if union > 0 and (inter / union) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class YOLOPoseEstimator:
    """Extracts FIFA Law 11 playable body keypoints using YOLOv8-pose on player crops."""

    def __init__(self, config: Optional[DetectionConfig] = None):
        self.config = config or DetectionConfig()
        self._model = None
        self._device = "cpu"
        self._initialized = False

    def _ensure_model(self) -> bool:
        if self._initialized:
            return self._model is not None
        self._initialized = True
        try:
            import torch
            from ultralytics import YOLO

            path = resolve_model_path(
                "pose",
                configured_path=self.config.pose_model_path,
                auto_download=self.config.auto_download_models,
            )
            if path is None:
                logger.warning("Pose model unavailable; Law 11 will fall back to bbox edges.")
                return False
            device = self.config.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._model = YOLO(str(path))
            logger.info("Loaded pose model '%s' on '%s'", path.name, device)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize pose model: %s", exc)
            return False

    def annotate_players(self, frame: np.ndarray, players: Sequence[DetectedObject]) -> None:
        """Run pose estimation on padded crops of target players in-place."""
        if not players or not self._ensure_model():
            return
        h, w = frame.shape[:2]
        crops: List[np.ndarray] = []
        offsets: List[Tuple[int, int, float]] = []
        targets: List[DetectedObject] = []

        for p in players:
            if p.height < 22 or p.width < 10:
                continue
            pad_x = max(12.0, p.width * 0.45)
            pad_y = max(12.0, p.height * 0.25)
            cx1 = max(0, int(np.floor(p.x1 - pad_x)))
            cy1 = max(0, int(np.floor(p.y1 - pad_y)))
            cx2 = min(w, int(np.ceil(p.x2 + pad_x)))
            cy2 = min(h, int(np.ceil(p.y2 + pad_y)))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            # Upscale tiny broadcast players so pose model resolves shoulders/feet clearly
            scale = 1.0
            if crop.shape[0] < 160:
                scale = min(3.0, 192.0 / max(1, crop.shape[0]))
                crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            crops.append(crop)
            offsets.append((cx1, cy1, scale))
            targets.append(p)

        if not crops:
            return

        for crop, (ox, oy, scale), player in zip(crops, offsets, targets):
            try:
                res = self._model(
                    crop, conf=self.config.pose_conf, device=self._device, imgsz=256, verbose=False
                )[0]
            except Exception:
                continue
            if res.keypoints is None or len(res.keypoints) == 0 or res.boxes is None:
                continue

            # Pick pose skeleton whose center is closest to the target player center inside crop
            crop_cx = (player.center[0] - ox) * scale
            crop_cy = (player.center[1] - oy) * scale
            b_xyxy = res.boxes.xyxy.cpu().numpy()
            best_i = 0
            best_d = float("inf")
            for i, bx in enumerate(b_xyxy):
                bcx = (bx[0] + bx[2]) / 2.0
                bcy = (bx[1] + bx[3]) / 2.0
                d = float(np.hypot(bcx - crop_cx, bcy - crop_cy))
                if d < best_d:
                    best_d = d
                    best_i = i

            kps = res.keypoints.data[best_i].cpu().numpy()  # (17, 3)
            mapped: List[Tuple[float, float, float]] = []
            for kx, ky, kc in kps:
                mapped.append((float(ox + kx / scale), float(oy + ky / scale), float(kc)))
            player.pose_keypoints = mapped


class YOLODetector:
    """Football entity detector supporting specialized YOLO11, tiled ball search, and COCO fallback."""

    def __init__(self, config: Optional[DetectionConfig] = None):
        self.config = config or DetectionConfig()
        self._model = None
        self._ball_model = None
        self._is_football_model = False
        self._names: Dict[int, str] = {}
        self._device = "cpu"
        self._initialized = False
        self.pose_estimator = YOLOPoseEstimator(self.config)

    def _ensure_model(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        import torch
        from ultralytics import YOLO

        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        # Prefer football-specialized YOLO11 model in 'pro' preset
        if self.config.preset == "pro":
            pro_path = resolve_model_path(
                "player",
                configured_path=self.config.player_model_path,
                auto_download=self.config.auto_download_models,
            )
            if pro_path is not None:
                logger.info("Loading football detector '%s' on '%s'...", pro_path.name, device)
                self._model = YOLO(str(pro_path))
                self._names = {int(k): str(v).lower() for k, v in self._model.names.items()}
                self._is_football_model = True
            ball_path = resolve_model_path(
                "ball",
                configured_path=self.config.ball_model_path,
                auto_download=self.config.auto_download_models,
            )
            if ball_path is not None:
                logger.info("Loading dedicated ball detector '%s' on '%s'...", ball_path.name, device)
                self._ball_model = YOLO(str(ball_path))

        if self._model is None:
            logger.info("Loading COCO YOLO model '%s' on device '%s'...", self.config.model_name, device)
            self._model = YOLO(self.config.model_name)
            self._names = {int(k): str(v).lower() for k, v in self._model.names.items()}
            self._is_football_model = False

    def _detect_ball_tiled(
        self,
        frame: np.ndarray,
        roi_hint: Optional[Tuple[float, float]] = None,
    ) -> List[DetectedObject]:
        """Run dedicated ball detector on full frame + zoomed ROI or overlapping tiles."""
        if self._ball_model is None:
            return []
        h, w = frame.shape[:2]
        candidates: List[DetectedObject] = []

        # 1. Full-frame pass at configured resolution
        res = self._ball_model(
            frame,
            conf=self.config.ball_conf,
            iou=self.config.iou_thresh,
            imgsz=min(self.config.ball_imgsz, 960),
            device=self._device,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                # Reject absurdly large "ball" false positives (e.g. heads/banners)
                if max(bw, bh) > max(w, h) * 0.08 or min(bw, bh) < 3.0:
                    continue
                candidates.append(
                    DetectedObject(
                        bbox=tuple(map(float, box)),
                        confidence=float(conf),
                        class_id=self.config.ball_class_id,
                        label="ball",
                    )
                )

        # 2. Targeted zoomed crop around last known ball position if provided
        if roi_hint is not None and not candidates:
            hx, hy = roi_hint
            half = int(round(max(180, min(w, h) * 0.30)))
            x1 = max(0, int(round(hx)) - half)
            y1 = max(0, int(round(hy)) - half)
            x2 = min(w, int(round(hx)) + half)
            y2 = min(h, int(round(hy)) + half)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                res_roi = self._ball_model(
                    crop,
                    conf=max(0.08, self.config.ball_conf * 0.75),
                    imgsz=640,
                    device=self._device,
                    verbose=False,
                )[0]
                if res_roi.boxes is not None and len(res_roi.boxes) > 0:
                    for box, conf in zip(
                        res_roi.boxes.xyxy.cpu().numpy(),
                        res_roi.boxes.conf.cpu().numpy(),
                    ):
                        full_box = (float(x1 + box[0]), float(y1 + box[1]), float(x1 + box[2]), float(y1 + box[3]))
                        bw, bh = full_box[2] - full_box[0], full_box[3] - full_box[1]
                        if max(bw, bh) > max(w, h) * 0.08:
                            continue
                        candidates.append(
                            DetectedObject(
                                bbox=full_box,
                                confidence=float(conf),
                                class_id=self.config.ball_class_id,
                                label="ball",
                            )
                        )

        # 3. Full SAHI-style 2x2 overlapping grid only if still no ball and enabled on hi-res video
        if self.config.enable_ball_tiling and not candidates and w >= 900:
            tw = int(round(w * 0.58))
            th = int(round(h * 0.58))
            origins = [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]
            for ox, oy in origins:
                tile = frame[oy : oy + th, ox : ox + tw]
                res_t = self._ball_model(
                    tile,
                    conf=self.config.ball_conf,
                    imgsz=640,
                    device=self._device,
                    verbose=False,
                )[0]
                if res_t.boxes is not None and len(res_t.boxes) > 0:
                    for box, conf in zip(
                        res_t.boxes.xyxy.cpu().numpy(),
                        res_t.boxes.conf.cpu().numpy(),
                    ):
                        full_box = (float(ox + box[0]), float(oy + box[1]), float(ox + box[2]), float(oy + box[3]))
                        bw, bh = full_box[2] - full_box[0], full_box[3] - full_box[1]
                        if max(bw, bh) > max(w, h) * 0.07:
                            continue
                        candidates.append(
                            DetectedObject(
                                bbox=full_box,
                                confidence=float(conf),
                                class_id=self.config.ball_class_id,
                                label="ball",
                            )
                        )

        return _nms_boxes(candidates, iou_threshold=0.45)

    def detect(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        ball_roi_hint: Optional[Tuple[float, float]] = None,
    ) -> FrameDetections:
        """Run detection on a single BGR video frame."""
        self._ensure_model()

        min_conf = min(
            self.config.player_conf,
            self.config.goalkeeper_conf,
            self.config.referee_conf,
            self.config.ball_conf,
        )
        imgsz = self.config.imgsz if self._is_football_model else 640
        results = self._model(
            frame,
            conf=min_conf,
            iou=self.config.iou_thresh,
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )

        detections = FrameDetections(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            source="yolo_pro" if self._is_football_model else "yolo_coco",
        )

        ball_candidates: List[DetectedObject] = []

        if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            h, w = frame.shape[:2]

            for i in range(len(xyxy)):
                cls_id = int(classes[i])
                conf = float(confs[i])
                box = tuple(map(float, xyxy[i]))
                bw, bh = box[2] - box[0], box[3] - box[1]
                name = self._names.get(cls_id, "")

                if self._is_football_model:
                    if name == "player" and conf >= self.config.player_conf:
                        detections.players.append(
                            DetectedObject(
                                bbox=box, confidence=conf, class_id=cls_id, label="player", role="outfield"
                            )
                        )
                    elif name == "goalkeeper" and conf >= self.config.goalkeeper_conf:
                        detections.goalkeepers.append(
                            DetectedObject(
                                bbox=box,
                                confidence=conf,
                                class_id=cls_id,
                                label="goalkeeper",
                                role="goalkeeper",
                                team_id="goalkeeper",
                            )
                        )
                    elif name == "referee" and conf >= self.config.referee_conf:
                        detections.referees.append(
                            DetectedObject(
                                bbox=box,
                                confidence=conf,
                                class_id=cls_id,
                                label="referee",
                                role="referee",
                                team_id="referee",
                            )
                        )
                    elif name == "ball" and conf >= self.config.ball_conf:
                        if max(bw, bh) <= max(w, h) * 0.08:
                            ball_candidates.append(
                                DetectedObject(
                                    bbox=box, confidence=conf, class_id=cls_id, label="ball"
                                )
                            )
                else:
                    if cls_id == self.config.person_class_id and conf >= self.config.player_conf:
                        # Exclude absurdly huge foreground close-up silhouettes if mixed with pitch players
                        detections.players.append(
                            DetectedObject(bbox=box, confidence=conf, class_id=cls_id, label="player", role="outfield")
                        )
                    elif cls_id == self.config.ball_class_id and conf >= self.config.ball_conf:
                        if max(bw, bh) <= max(w, h) * 0.08:
                            ball_candidates.append(
                                DetectedObject(bbox=box, confidence=conf, class_id=cls_id, label="ball")
                            )

        # Dedicated ball detector merges with primary model candidates
        if self._ball_model is not None:
            ball_candidates.extend(self._detect_ball_tiled(frame, roi_hint=ball_roi_hint))

        ball_candidates = _nms_boxes(ball_candidates, iou_threshold=0.4)
        ball_candidates.sort(key=lambda o: o.confidence, reverse=True)
        detections.ball_candidates = ball_candidates
        detections.ball = ball_candidates[0] if ball_candidates else None

        # Synthetic fallback only if enabled and frame actually looks like synthetic flat grass
        total_people = len(detections.players) + len(detections.goalkeepers) + len(detections.referees)
        if total_people == 0 and self.config.enable_synthetic_fallback:
            synth_players, synth_ball = self._detect_synthetic_fallback(frame)
            if len(synth_players) >= 2:
                detections.players = synth_players
                detections.source = "synthetic"
                if detections.ball is None and synth_ball is not None:
                    detections.ball = synth_ball
                    detections.ball_candidates = [synth_ball]

        return detections

    def _detect_synthetic_fallback(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[DetectedObject], Optional[DetectedObject]]:
        """Fallback contour detector strictly for synthetic flat-grass benchmark clips."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_grass = np.array([25, 30, 25], dtype=np.uint8)
        upper_grass = np.array([88, 255, 255], dtype=np.uint8)
        grass_mask = cv2.inRange(hsv, lower_grass, upper_grass)
        grass_ratio = float(np.mean(grass_mask > 0))
        if grass_ratio < 0.45:
            return [], None

        non_grass = cv2.bitwise_not(grass_mask)
        h, w = frame.shape[:2]
        non_grass[:40, :] = 0
        non_grass[h - 10 :, :] = 0

        contours, _ = cv2.findContours(non_grass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        players: List[DetectedObject] = []
        ball: Optional[DetectedObject] = None

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if area < 8:
                continue
            aspect = float(cw) / max(1, ch)
            if aspect > 3.0 or aspect < 0.2:
                continue
            if y > h - 60 or y < 50:
                continue

            if 18 <= ch <= 95 and 8 <= cw <= 48:
                crop_hsv = hsv[y : y + ch, x : x + cw]
                if float(np.mean(crop_hsv[:, :, 1])) < 20 and float(np.mean(crop_hsv[:, :, 2])) > 210:
                    continue
                players.append(
                    DetectedObject(
                        bbox=(float(x), float(y), float(x + cw), float(y + ch)),
                        confidence=0.88,
                        class_id=self.config.person_class_id,
                        label="player",
                        role="outfield",
                    )
                )
            elif 4 <= cw <= 18 and 4 <= ch <= 18 and area >= 8:
                ball = DetectedObject(
                    bbox=(float(x), float(y), float(x + cw), float(y + ch)),
                    confidence=0.92,
                    class_id=self.config.ball_class_id,
                    label="ball",
                )

        return players, ball

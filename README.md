# pyvar — Semi-Automated Football VAR Studio

`pyvar` is an assistive single-camera football Video Assistant Referee (VAR) system combining specialized football vision models, SoccerNet 29-keypoint pitch calibration, pose-based FIFA Law 11 offside geometry, a Starlette REST + SSE API, and a modern **Next.js** monochrome SaaS web studio.

---

## Key Capabilities

- **Specialized Football Detection & Pose (`detection/detector.py`)**:
  - `pro` preset: YOLO11m player/goalkeeper/referee/ball model + dedicated YOLO11n ball detector with ROI tracking and 2×2 SAHI-style tiling fallback.
  - `fast` preset: Lightweight COCO YOLOv8n fallback.
  - **YOLOv8-pose Law 11 body-part estimation**: Extracts 17 COCO keypoints on upscaled padded player crops, dropping legal scoring parts (head, shoulders, hips, knees, ankles — excluding elbows/wrists) vertically onto the pitch plane.
- **Camera Motion Compensation & Tracking (`detection/cmc.py`, `detection/tracker.py`, `detection/ball_tracker.py`)**:
  - Player-masked Shi-Tomasi + forward/backward optical flow (ORB fallback) with RANSAC warping and HSV scene-cut detection.
  - ByteTrack persistent IDs with CMC history warping and temporal role voting.
  - Multi-hypothesis **Ball Kalman Tracker** with occlusion coasting and offline gap interpolation.
- **Team Classification (`teams/classifier.py`)**:
  - CIELAB luminance-downweighted KMeans clustering with white-kit preservation, striped-kit dominant pixel voting, multi-frame sample refitting, black-referee override, temporal majority voting, and one-click team swap.
- **Automatic & Manual Pitch Calibration (`pitch/keypoint_detector.py`, `pitch/line_detection.py`, `pitch/homography.py`)**:
  - 29-keypoint `Soccana_Keypoint` (YOLO11-pose) mapped directly to FIFA `105m × 68m` coordinates (`y=0` far touchline, `y=68` near touchline).
  - Powell distance-transform white-line micro-refinement using shadow-invariant morphological top-hat extraction.
  - Geometric validation (collinearity, bowtie, orientation, Jacobian sign), DLT refinement on RANSAC inliers, and 31 clickable landmarks for manual calibration fallback.
- **Event & Law 11/10 Engines (`events/pass_detector.py`, `events/offside.py`, `events/goal_line.py`)**:
  - Ranked offline & online pass candidate detection from metric ball velocity, direction angle, proximity, and departure bonus.
  - Full Law 11 offside handling: halfway-line clamping, cut-back ball reference line, sweeper-keeper handling, restart exemptions (`throw_in`, `corner`, `goal_kick`), per-attacker evaluations, and dynamic RSS uncertainty budget (`perspective`, `calibration`, `localization`, `sampling`).
  - FIFA Law 10 goal-line crossing check (ball center minus `0.11m` radius between goalposts).
- **Monochrome Editorial Renderer & H.264 Export (`render/overlay.py`, `utils/video_io.py`)**:
  - Swiss-editorial black-and-white (`monochrome`) or `broadcast` theme with pose skeletons, vertical body-part drop-lines, offside zone wash, 2.2× magnifier loupe PiP, crisp `105×68m` tactical radar, and PyAV `libx264` (`yuv420p`, `+faststart`) MP4 export.
- **Next.js Monochrome SaaS Web Studio (`web/`)**:
  - Drag-and-drop video upload with auto H.264 proxy transcoding and Range-request scrubbing.
  - Bento-grid black-and-white UI (dark/light monochrome toggle), Space Grotesk / Inter / JetBrains Mono typography, split-screen Compare slider, clickable timeline pass/goal ticks, interactive SVG pitch radar, 29-kp/manual calibration canvas, real-time SSE job progress, sortable attacker table, and PNG/JSON/MP4 exports.

---

## Project Structure

```text
pyvar/
  main.py                 # CLI entry point (--serve, batch export, --ui, --gui)
  config.py               # Typed dataclass configuration & presets
  api/
    server.py             # Starlette REST + SSE API & H.264 Range streaming
  pipeline/
    engine.py             # End-to-end VARPipeline orchestrator
  detection/
    detector.py           # YOLO11m/YOLO11n + YOLOv8-pose Law 11 estimator
    tracker.py            # ByteTrack + CMC warping + temporal role voting
    cmc.py                # Camera motion compensation & scene-cut detector
    ball_tracker.py       # Ball Kalman tracker & gap interpolation
  teams/
    classifier.py         # CIELAB KMeans jersey classifier & temporal voting
  pitch/
    keypoint_detector.py  # 29-keypoint SoccerNet pitch calibrator
    line_detection.py     # Grass contour + morphological top-hat line extractor
    homography.py         # Homography validation, DLT refinement, propagation
  events/
    pass_detector.py      # Ranked pass release detection
    offside.py            # FIFA Law 11 offside & dynamic uncertainty engine
    goal_line.py          # FIFA Law 10 goal-line crossing detector
  render/
    overlay.py            # Monochrome/broadcast VAR overlays & minimap
  utils/
    models.py             # Lazy pretrained weights downloader & status
    video_io.py           # PyAV H.264 writer, transcoding, frame probing
    sample_video.py       # Synthetic benchmark clip generator
  web/                    # Next.js 15 App Router monochrome SaaS frontend
  ui/
    review.py             # Legacy Streamlit / OpenCV desktop review UI
  tests/                  # Pytest suite for geometry, CV, Law 11 & Law 10
```

---

## Setup & Usage

### 1. Python Backend Environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Pretrained weights (`yolo-football-player-detection.pt`, `yolo-football-ball-detection.pt`, `soccana-keypoint.pt`, `yolov8n-pose.pt`) are lazily downloaded to `models/` on first use (gitignored).

### 2. Launch the Web Studio (Recommended)

Terminal 1 — Python Starlette API (`http://127.0.0.1:8000`):
```bash
python main.py --serve
```

Terminal 2 — Next.js Frontend (`http://localhost:3000`):
```bash
cd web
npm install
npm run dev
```

Open `http://localhost:3000` to upload match clips, calibrate, inspect pass candidates, adjust Law 11 options, and export H.264 MP4 / PNG / JSON decisions.

### 3. CLI Batch Processing

```bash
# Synthetic benchmark
python main.py --generate-sample --out output/sample_var.mp4

# Real match clip
python main.py --video data/my_match.mp4 --out output/my_match_var.mp4 --stride 2 --preset pro --theme monochrome

# Key CLI flags
# --preset pro|fast   --theme monochrome|broadcast   --stride <N>
# --pass-frame <idx>  --attack-direction auto|left|right
# --restart-type open_play|throw_in|corner|goal_kick
# --foot-mode pose|bottom_center|leading_edge  --no-pose  --freeze-sec 2.0
# --serve [--host 127.0.0.1 --port 8000]  --ui  --gui
```

---

## Testing

```bash
pytest -v tests/
```

---

## Assistive Technology Disclaimer

`pyvar` is an assistive computer vision system for analysis and demonstration — **not** official FIFA/IFAB VAR technology. Single-camera broadcast footage is subject to optical perspective distortion, lens aberration, motion blur, occlusion, and frame-rate sampling error. Every decision reports an estimated dynamic RSS uncertainty band (`±cm`) alongside the verdict.

"""Starlette REST + SSE API server for pyvar.

Provides clip upload (with H.264 proxy transcoding), Range-request video
streaming, automatic & manual pitch calibration, background VAR analysis
with real-time SSE progress, instant Law 11 frame evaluation with pose,
team swapping, and H.264 / PNG / JSON exports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import asyncio
import base64
import json
import logging
import re
import shutil
import threading
import time
import uuid

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from config import VARConfig, setup_logger
from pitch.homography import HomographyEstimator, get_all_named_landmarks
from pipeline.engine import VARPipeline
from utils.models import get_models_status
from utils.video_io import extract_frame_at, probe_video, transcode_to_h264

logger = setup_logger("INFO")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_ROOT / "var_workspace"
CLIPS_DIR = WORKSPACE_DIR / "clips"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")

# Shared pipeline cache (lazy-loads YOLO weights once per preset)
_pipelines: Dict[str, VARPipeline] = {}
_pipeline_lock = threading.Lock()


def _get_pipeline(preset: str = "pro", enable_pose: bool = True) -> VARPipeline:
    key = f"{preset}:{int(enable_pose)}"
    with _pipeline_lock:
        if key not in _pipelines:
            cfg = VARConfig()
            cfg.detection.preset = preset
            cfg.detection.enable_pose = enable_pose
            cfg.render.theme = "monochrome"
            _pipelines[key] = VARPipeline(cfg)
        return _pipelines[key]


@dataclass
class JobState:
    job_id: str
    clip_id: str
    kind: str  # 'analyze' | 'export'
    status: str = "queued"  # 'queued' | 'running' | 'done' | 'error'
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    meta: dict = field(default_factory=dict)
    result: Optional[dict] = None
    error: Optional[str] = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "clip_id": self.clip_id,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": round(float(self.progress), 4),
            "message": self.message,
            "meta": self.meta,
            "result": self.result,
            "error": self.error,
            "updated_at": self.updated_at,
        }


_jobs: Dict[str, JobState] = {}
_jobs_lock = threading.Lock()


def _clip_dir(clip_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
    return CLIPS_DIR / safe_id


def _load_clip_meta(clip_id: str) -> Optional[dict]:
    meta_file = _clip_dir(clip_id) / "meta.json"
    if not meta_file.exists():
        return None
    with open(meta_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_clip_meta(clip_id: str, data: dict) -> None:
    d = _clip_dir(clip_id)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "meta.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_analysis(clip_id: str) -> Optional[dict]:
    f = _clip_dir(clip_id) / "analysis.json"
    if not f.exists():
        return None
    with open(f, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_analysis(clip_id: str, data: dict) -> None:
    d = _clip_dir(clip_id)
    with open(d / "analysis.json", "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def _load_manual_homography(clip_id: str) -> Optional[np.ndarray]:
    f = _clip_dir(clip_id) / "calibration.json"
    if not f.exists():
        return None
    with open(f, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    h = data.get("homography")
    return np.array(h, dtype=np.float32) if h else None


def _encode_jpg_data_url(bgr: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG preview.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_thumbnail(video_path: Path, thumb_path: Path) -> None:
    meta = probe_video(video_path)
    mid = max(0, meta.frame_count // 3)
    frame = extract_frame_at(video_path, mid)
    if frame is None:
        frame = extract_frame_at(video_path, 0)
    if frame is not None:
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(frame, (640, int(round(h * (640 / w)))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(thumb_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])


def _register_clip_file(clip_id: str, src_path: Path, display_name: str, is_sample: bool = False) -> dict:
    d = _clip_dir(clip_id)
    d.mkdir(parents=True, exist_ok=True)
    raw_dst = d / f"source{src_path.suffix.lower() or '.mp4'}"
    if src_path.resolve() != raw_dst.resolve():
        shutil.copy2(src_path, raw_dst)

    meta = probe_video(raw_dst)
    web_dst = d / "playback.mp4"
    # Browser `<video>` requires H.264 (avc1/h264) for universal playback
    if meta.codec.lower() not in ("h264", "avc1") or src_path.suffix.lower() != ".mp4":
        try:
            transcode_to_h264(raw_dst, web_dst, max_width=1280)
            playback_path = web_dst
        except Exception as exc:
            logger.warning("H.264 proxy transcode failed (%s); using source", exc)
            playback_path = raw_dst
    else:
        playback_path = raw_dst

    thumb_path = d / "thumbnail.jpg"
    _build_thumbnail(playback_path, thumb_path)
    pb_meta = probe_video(playback_path)

    record = {
        "clip_id": clip_id,
        "name": display_name,
        "is_sample": is_sample,
        "created_at": time.time(),
        "video_path": str(playback_path),
        "width": pb_meta.width,
        "height": pb_meta.height,
        "fps": round(pb_meta.fps, 3),
        "frame_count": pb_meta.frame_count,
        "duration_sec": round(pb_meta.duration_sec, 2),
        "codec": pb_meta.codec,
        "size_mb": round(playback_path.stat().st_size / (1024 * 1024), 2),
        "has_analysis": False,
        "has_export": False,
    }
    _save_clip_meta(clip_id, record)
    return record


def _seed_sample_clips() -> None:
    """Register existing bundled clips (data/my_match.mp4, data/sample_match.mp4) once."""
    samples = [
        ("sample_real_match", PROJECT_ROOT / "data" / "my_match.mp4", "Real Broadcast Clip (my_match.mp4)"),
        ("sample_synthetic", PROJECT_ROOT / "data" / "sample_match.mp4", "Synthetic Benchmark (sample_match.mp4)"),
    ]
    for cid, p, label in samples:
        if p.exists() and not (_clip_dir(cid) / "meta.json").exists():
            try:
                _register_clip_file(cid, p, label, is_sample=True)
                logger.info("Seeded clip '%s' from %s", cid, p)
            except Exception as exc:
                logger.warning("Could not seed clip '%s': %s", cid, exc)


def _range_file_response(path: Path, request: Request, content_type: str = "video/mp4") -> Response:
    if not path.exists():
        return JSONResponse({"error": "File not found"}, status_code=404)
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=content_type, headers={"Accept-Ranges": "bytes"})

    m = RANGE_RE.match(range_header.strip())
    if not m:
        return FileResponse(path, media_type=content_type, headers={"Accept-Ranges": "bytes"})
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else file_size - 1
    end = min(end, file_size - 1)
    if start >= file_size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    chunk_len = end - start + 1

    def _iter_file():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        _iter_file(),
        status_code=206,
        media_type=content_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
        },
    )


def _enrich_clip(meta: dict) -> dict:
    d = _clip_dir(meta["clip_id"])
    analysis_path = d / "analysis.json"
    calib_path = d / "calibration.json"
    export_mp4 = d / "export_var.mp4"
    export_png = d / "export_decision.png"
    meta["has_analysis"] = analysis_path.exists()
    meta["has_manual_calibration"] = calib_path.exists()
    meta["has_export"] = export_mp4.exists()
    meta["has_decision_png"] = export_png.exists()
    if calib_path.exists():
        try:
            with open(calib_path, "r", encoding="utf-8") as fh:
                c = json.load(fh)
            meta["manual_calibration_conf"] = c.get("confidence", 0.0)
            meta["manual_calibration_points"] = c.get("points", [])
        except Exception:
            pass
    return meta


# ---- Route Handlers ----

async def health(request: Request) -> JSONResponse:
    import torch

    return JSONResponse(
        {
            "status": "ok",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "models": get_models_status(),
        }
    )


async def list_landmarks(request: Request) -> JSONResponse:
    return JSONResponse({"pitch_length": 105.0, "pitch_width": 68.0, "landmarks": get_all_named_landmarks()})


async def list_clips(request: Request) -> JSONResponse:
    clips: List[dict] = []
    if CLIPS_DIR.exists():
        for entry in sorted(CLIPS_DIR.iterdir()):
            meta_file = entry / "meta.json"
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as fh:
                    clips.append(_enrich_clip(json.load(fh)))
    clips.sort(key=lambda c: c.get("created_at", 0), reverse=True)
    return JSONResponse({"clips": clips})


async def upload_clip(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "filename"):
        return JSONResponse({"error": "No video file provided under form field 'file'."}, status_code=400)

    filename = Path(upload.filename or "clip.mp4").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse({"error": f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"}, status_code=400)

    clip_id = f"clip_{uuid.uuid4().hex[:10]}"
    tmp_dir = _clip_dir(clip_id)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_path = tmp_dir / f"source{ext}"

    with open(raw_path, "wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    try:
        record = _register_clip_file(clip_id, raw_path, filename, is_sample=False)
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse({"error": f"Failed to process video: {exc}"}, status_code=400)

    return JSONResponse({"clip": _enrich_clip(record)}, status_code=201)


async def delete_clip(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    d = _clip_dir(clip_id)
    if not d.exists():
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    shutil.rmtree(d, ignore_errors=True)
    return JSONResponse({"deleted": clip_id})


async def get_clip_video(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    if not meta:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    return _range_file_response(Path(meta["video_path"]), request, "video/mp4")


async def get_clip_thumbnail(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    thumb = _clip_dir(clip_id) / "thumbnail.jpg"
    if not thumb.exists():
        return JSONResponse({"error": "Thumbnail not found"}, status_code=404)
    return FileResponse(thumb, media_type="image/jpeg")


async def get_clip_frame(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    idx = int(request.path_params["idx"])
    meta = _load_clip_meta(clip_id)
    if not meta:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    frame = extract_frame_at(meta["video_path"], idx)
    if frame is None:
        return JSONResponse({"error": "Frame could not be read"}, status_code=404)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return JSONResponse({"error": "JPEG encode failed"}, status_code=500)
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=300"})


async def get_clip_analysis(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    analysis = _load_analysis(clip_id)
    if analysis is None:
        return JSONResponse({"error": "No analysis cached for this clip"}, status_code=404)
    # Strip heavy per-frame player lists? Keep lightweight compact frame index summary for timeline
    compact_frames = [
        {
            "frame_index": r["frame_index"],
            "timestamp_ms": r["timestamp_ms"],
            "player_count": len(r.get("players", [])),
            "has_ball": r.get("ball_px") is not None,
            "ball_interpolated": r.get("ball_interpolated", False),
            "homography_conf": r.get("homography_conf", 0.0),
            "homography_source": r.get("homography_source", "none"),
            "scene_cut": r.get("scene_cut", False),
        }
        for r in analysis.get("frames", [])
    ]
    return JSONResponse(
        {
            "clip_id": clip_id,
            "metadata": analysis.get("metadata"),
            "stride": analysis.get("stride"),
            "processed_frames": analysis.get("processed_frames"),
            "elapsed_sec": analysis.get("elapsed_sec"),
            "calibrated_frame_ratio": analysis.get("calibrated_frame_ratio"),
            "team_swatches": analysis.get("team_swatches", {}),
            "pass_candidates": analysis.get("pass_candidates", []),
            "goal_events": analysis.get("goal_events", []),
            "scene_cuts": analysis.get("scene_cuts", []),
            "last_keypoints": analysis.get("last_keypoints", []),
            "timeline": compact_frames,
        }
    )


async def auto_calibrate_clip(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    if not meta:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    body = await request.json() if (await request.body()) else {}
    frame_idx = int(body.get("frame_index", 0))
    frame = extract_frame_at(meta["video_path"], frame_idx)
    if frame is None:
        return JSONResponse({"error": "Could not read requested frame"}, status_code=400)

    pipe = _get_pipeline(preset=body.get("preset", "pro"), enable_pose=False)
    h_mat, conf, kps, src = pipe.auto_calibrate_frame(frame)

    preview = frame.copy()
    if h_mat is not None:
        pipe.renderer._draw_pitch_mesh(preview, h_mat)
    pipe.renderer._draw_pitch_keypoints(preview, kps)

    return JSONResponse(
        {
            "calibrated": h_mat is not None,
            "confidence": round(float(conf), 3),
            "source": src,
            "keypoints": kps,
            "homography": h_mat.tolist() if h_mat is not None else None,
            "preview_data_url": _encode_jpg_data_url(preview),
        }
    )


async def manual_calibrate_clip(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    if not meta:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    body = await request.json()
    points = body.get("points", [])
    frame_idx = int(body.get("frame_index", 0))
    if len(points) < 4:
        return JSONResponse({"error": "At least 4 point correspondences are required."}, status_code=400)

    img_pts = np.array([p["image_xy"] for p in points], dtype=np.float32)
    pit_pts = np.array([p["pitch_xy"] for p in points], dtype=np.float32)
    est = HomographyEstimator()
    h_mat, conf = est.compute_from_points(img_pts, pit_pts, source="manual", smooth=False)
    if h_mat is None:
        return JSONResponse(
            {
                "calibrated": False,
                "confidence": round(float(conf), 3),
                "error": "Points are collinear, bowtied, or produce an implausible projection. Re-check point order and landmark selection.",
            },
            status_code=422,
        )

    calib_record = {
        "frame_index": frame_idx,
        "confidence": round(float(conf), 3),
        "reprojection_error_m": round(float(est.last_reprojection_error_m), 3),
        "homography": h_mat.tolist(),
        "points": points,
    }
    with open(_clip_dir(clip_id) / "calibration.json", "w", encoding="utf-8") as fh:
        json.dump(calib_record, fh, indent=2)

    # Also patch existing cached analysis frames if user asks to apply globally
    analysis = _load_analysis(clip_id)
    if analysis is not None and body.get("apply_to_analysis", True):
        for r in analysis.get("frames", []):
            r["homography"] = h_mat.tolist()
            r["homography_conf"] = round(float(conf), 3)
            r["homography_err_m"] = round(float(est.last_reprojection_error_m), 3)
            r["homography_source"] = "manual"
            # Reproject stored players & ball immediately
            for pl in r.get("players", []):
                pt = est.frame_to_pitch(np.array(pl["foot_px"], dtype=np.float32))
                pl["pitch_xy"] = [round(float(pt[0]), 2), round(float(pt[1]), 2)]
            if r.get("ball_px"):
                bp = est.frame_to_pitch(np.array(r["ball_px"], dtype=np.float32))
                r["ball_pitch"] = [round(float(bp[0]), 2), round(float(bp[1]), 2)]
        analysis["calibrated_frame_ratio"] = 1.0
        _save_analysis(clip_id, analysis)

    frame = extract_frame_at(meta["video_path"], frame_idx)
    preview_url = None
    if frame is not None:
        pipe = _get_pipeline(enable_pose=False)
        pipe.renderer._draw_pitch_mesh(frame, h_mat)
        for pt in points:
            u, v = int(round(pt["image_xy"][0])), int(round(pt["image_xy"][1]))
            cv2.circle(frame, (u, v), 6, (10, 10, 12), -1, cv2.LINE_AA)
            cv2.circle(frame, (u, v), 4, (255, 255, 255), -1, cv2.LINE_AA)
        preview_url = _encode_jpg_data_url(frame)

    return JSONResponse({**calib_record, "calibrated": True, "preview_data_url": preview_url})


async def clear_calibration(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    f = _clip_dir(clip_id) / "calibration.json"
    if f.exists():
        f.unlink()
    return JSONResponse({"cleared": True})


async def start_analyze_job(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    if not meta:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    body = await request.json() if (await request.body()) else {}
    stride = max(1, min(10, int(body.get("stride", 2))))
    preset = body.get("preset", "pro")
    max_frames = int(body.get("max_frames", 0))
    use_manual = bool(body.get("use_manual_calibration", True))

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job = JobState(job_id=job_id, clip_id=clip_id, kind="analyze", status="queued", message="Starting VAR analysis...")
    with _jobs_lock:
        _jobs[job_id] = job

    def _run():
        try:
            job.status = "running"
            job.stage = "loading_models"
            job.message = f"Loading {preset.upper()} football vision models..."
            job.updated_at = time.time()

            cfg = VARConfig()
            cfg.detection.preset = preset
            cfg.stride = stride
            cfg.render.theme = "monochrome"
            pipe = VARPipeline(cfg)

            manual_h = _load_manual_homography(clip_id) if use_manual else None

            def _cb(stage: str, pct: float, msg: str, extra: dict) -> None:
                job.stage = stage
                job.progress = pct
                job.message = msg
                job.meta = extra
                job.updated_at = time.time()

            analysis = pipe.analyze_clip(
                meta["video_path"],
                manual_homography=manual_h,
                max_frames=max_frames,
                progress_cb=_cb,
            )
            _save_analysis(clip_id, analysis)

            job.status = "done"
            job.stage = "done"
            job.progress = 1.0
            job.message = f"Analyzed {analysis['processed_frames']} frames in {analysis['elapsed_sec']}s"
            job.result = {
                "processed_frames": analysis["processed_frames"],
                "calibrated_frame_ratio": analysis["calibrated_frame_ratio"],
                "pass_candidates": analysis["pass_candidates"],
                "goal_events": analysis["goal_events"],
                "elapsed_sec": analysis["elapsed_sec"],
            }
            job.updated_at = time.time()
        except Exception as exc:
            logger.exception("Analyze job failed: %s", exc)
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = f"Analysis failed: {exc}"
            job.updated_at = time.time()

    threading.Thread(target=_run, daemon=True).start()
    return JSONResponse({"job_id": job_id, "job": job.to_dict()}, status_code=202)


async def get_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse(job.to_dict())


async def stream_job_sse(request: Request) -> StreamingResponse:
    job_id = request.path_params["job_id"]

    async def _gen():
        last_sent = None
        while True:
            with _jobs_lock:
                job = _jobs.get(job_id)
            if not job:
                yield f"data: {json.dumps({'status': 'error', 'error': 'Job not found'})}\n\n"
                break
            snap = json.dumps(job.to_dict())
            if snap != last_sent:
                yield f"data: {snap}\n\n"
                last_sent = snap
            if job.status in ("done", "error"):
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


async def evaluate_clip_frame(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    analysis = _load_analysis(clip_id)
    if not meta or not analysis:
        return JSONResponse({"error": "Run clip analysis first before evaluating a pass frame."}, status_code=400)

    body = await request.json()
    pass_frame = int(body.get("pass_frame", 0))
    attack_direction = str(body.get("attack_direction", "auto"))
    attacking_team = str(body.get("attacking_team", "auto"))
    target_attacker_id = body.get("target_attacker_id")
    if target_attacker_id is not None:
        target_attacker_id = int(target_attacker_id)
    restart_type = str(body.get("restart_type", "open_play"))
    foot_mode = str(body.get("foot_mode", "pose"))
    render_options = body.get("render_options") or {}
    enable_pose = foot_mode == "pose"

    manual_h = _load_manual_homography(clip_id) if body.get("use_manual_calibration", False) else None
    pipe = _get_pipeline(preset=body.get("preset", "pro"), enable_pose=enable_pose)

    payload, annotated = pipe.evaluate_frame_from_analysis(
        video_path=meta["video_path"],
        analysis=analysis,
        pass_frame=pass_frame,
        attack_direction=attack_direction,
        attacking_team=attacking_team,
        target_attacker_id=target_attacker_id,
        restart_type=restart_type,
        foot_mode=foot_mode,
        override_homography=manual_h,
        render_options=render_options,
    )

    # Save latest decision PNG & JSON report for one-click download
    d = _clip_dir(clip_id)
    cv2.imwrite(str(d / "export_decision.png"), annotated)
    with open(d / "export_report.json", "w", encoding="utf-8") as fh:
        json.dump({"clip": meta["name"], "decision": payload, "pass_candidates": analysis.get("pass_candidates", []), "goal_events": analysis.get("goal_events", [])}, fh, indent=2)

    payload["annotated_image_data_url"] = _encode_jpg_data_url(annotated, quality=90)
    return JSONResponse(payload)


async def swap_teams(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    analysis = _load_analysis(clip_id)
    if analysis is None:
        return JSONResponse({"error": "No analysis cached"}, status_code=404)
    swap = {"team_a": "team_b", "team_b": "team_a"}
    for r in analysis.get("frames", []):
        for p in r.get("players", []):
            p["team_id"] = swap.get(p.get("team_id"), p.get("team_id"))
    sw = analysis.get("team_swatches", {})
    if "team_a" in sw and "team_b" in sw:
        sw["team_a"], sw["team_b"] = sw["team_b"], sw["team_a"]
        analysis["team_swatches"] = sw
    _save_analysis(clip_id, analysis)
    return JSONResponse({"swapped": True, "team_swatches": analysis.get("team_swatches", {})})


async def export_clip(request: Request) -> JSONResponse:
    clip_id = request.path_params["clip_id"]
    meta = _load_clip_meta(clip_id)
    analysis = _load_analysis(clip_id)
    if not meta or not analysis:
        return JSONResponse({"error": "Clip must be analyzed before exporting."}, status_code=400)
    body = await request.json() if (await request.body()) else {}
    pass_frame = int(body.get("pass_frame", 0))
    freeze_seconds = float(body.get("freeze_seconds", 2.0))
    render_options = body.get("render_options") or {}

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job = JobState(job_id=job_id, clip_id=clip_id, kind="export", status="queued", message="Queued H.264 export...")
    with _jobs_lock:
        _jobs[job_id] = job

    def _run():
        try:
            job.status = "running"
            job.stage = "evaluating"
            job.message = "Evaluating Law 11 decision frame..."
            job.updated_at = time.time()

            pipe = _get_pipeline(preset=body.get("preset", "pro"), enable_pose=True)
            manual_h = _load_manual_homography(clip_id) if body.get("use_manual_calibration", False) else None
            payload, _ = pipe.evaluate_frame_from_analysis(
                video_path=meta["video_path"],
                analysis=analysis,
                pass_frame=pass_frame,
                attack_direction=str(body.get("attack_direction", "auto")),
                attacking_team=str(body.get("attacking_team", "auto")),
                target_attacker_id=body.get("target_attacker_id"),
                restart_type=str(body.get("restart_type", "open_play")),
                foot_mode=str(body.get("foot_mode", "pose")),
                override_homography=manual_h,
                render_options=render_options,
            )

            d = _clip_dir(clip_id)
            out_mp4 = d / "export_var.mp4"
            out_png = d / "export_decision.png"

            def _cb(stage: str, pct: float, msg: str, extra: dict) -> None:
                job.stage = stage
                job.progress = pct
                job.message = msg
                job.meta = extra
                job.updated_at = time.time()

            pipe.export_annotated_video(
                video_path=meta["video_path"],
                analysis=analysis,
                output_mp4=out_mp4,
                decision_png=out_png,
                pass_frame=payload["frame_index"],
                offside_payload=payload,
                freeze_seconds=freeze_seconds,
                render_options=render_options,
                progress_cb=_cb,
            )
            with open(d / "export_report.json", "w", encoding="utf-8") as fh:
                json.dump({"clip": meta["name"], "decision": payload}, fh, indent=2)

            job.status = "done"
            job.stage = "done"
            job.progress = 1.0
            job.message = "H.264 VAR export ready"
            job.result = {"video_url": f"/api/clips/{clip_id}/export/video", "image_url": f"/api/clips/{clip_id}/export/image"}
            job.updated_at = time.time()
        except Exception as exc:
            logger.exception("Export job failed: %s", exc)
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)
            job.message = f"Export failed: {exc}"
            job.updated_at = time.time()

    threading.Thread(target=_run, daemon=True).start()
    return JSONResponse({"job_id": job_id, "job": job.to_dict()}, status_code=202)


async def get_export_video(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    return _range_file_response(_clip_dir(clip_id) / "export_var.mp4", request, "video/mp4")


async def get_export_image(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    p = _clip_dir(clip_id) / "export_decision.png"
    if not p.exists():
        return JSONResponse({"error": "Decision graphic not found"}, status_code=404)
    return FileResponse(p, media_type="image/png", filename=f"pyvar_{clip_id}_decision.png")


async def get_export_report(request: Request) -> Response:
    clip_id = request.path_params["clip_id"]
    p = _clip_dir(clip_id) / "export_report.json"
    if not p.exists():
        return JSONResponse({"error": "Report not found"}, status_code=404)
    return FileResponse(p, media_type="application/json", filename=f"pyvar_{clip_id}_report.json")


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/landmarks", list_landmarks, methods=["GET"]),
    Route("/api/clips", list_clips, methods=["GET"]),
    Route("/api/clips/upload", upload_clip, methods=["POST"]),
    Route("/api/clips/{clip_id}", delete_clip, methods=["DELETE"]),
    Route("/api/clips/{clip_id}/video", get_clip_video, methods=["GET"]),
    Route("/api/clips/{clip_id}/thumbnail", get_clip_thumbnail, methods=["GET"]),
    Route("/api/clips/{clip_id}/frame/{idx:int}", get_clip_frame, methods=["GET"]),
    Route("/api/clips/{clip_id}/analysis", get_clip_analysis, methods=["GET"]),
    Route("/api/clips/{clip_id}/calibrate/auto", auto_calibrate_clip, methods=["POST"]),
    Route("/api/clips/{clip_id}/calibrate/manual", manual_calibrate_clip, methods=["POST"]),
    Route("/api/clips/{clip_id}/calibrate/clear", clear_calibration, methods=["POST"]),
    Route("/api/clips/{clip_id}/analyze", start_analyze_job, methods=["POST"]),
    Route("/api/clips/{clip_id}/evaluate", evaluate_clip_frame, methods=["POST"]),
    Route("/api/clips/{clip_id}/swap-teams", swap_teams, methods=["POST"]),
    Route("/api/clips/{clip_id}/export", export_clip, methods=["POST"]),
    Route("/api/clips/{clip_id}/export/video", get_export_video, methods=["GET"]),
    Route("/api/clips/{clip_id}/export/image", get_export_image, methods=["GET"]),
    Route("/api/clips/{clip_id}/export/report", get_export_report, methods=["GET"]),
    Route("/api/jobs/{job_id}", get_job, methods=["GET"]),
    Route("/api/jobs/{job_id}/stream", stream_job_sse, methods=["GET"]),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

_seed_sample_clips()
app = Starlette(debug=False, routes=routes, middleware=middleware)

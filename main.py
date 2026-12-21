"""CLI entry point for pyvar — semi-automated football VAR assistant.

Supports:
  - Full batch match analysis + H.264 broadcast export + JSON report
  - Specialized football models ('pro') or fast COCO fallback ('fast')
  - Monochrome editorial or broadcast accent rendering
  - FastAPI/Starlette API server mode (--serve) for the Next.js web app
  - Legacy OpenCV desktop GUI (--gui) and Streamlit dashboard (--ui)
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from config import VARConfig, setup_logger
from pipeline.engine import VARPipeline
from utils.sample_video import generate_sample_match_video


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyvar",
        description="pyvar: Semi-Automated Football VAR Assistant",
    )
    parser.add_argument("--video", type=str, default="", help="Path to input match video")
    parser.add_argument("--out", type=str, default="output/pyvar_annotated.mp4", help="Output H.264 MP4 path")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (default: 1)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Fallback COCO model name")
    parser.add_argument("--preset", type=str, choices=["pro", "fast"], default="pro", help="Detector preset")
    parser.add_argument("--theme", type=str, choices=["monochrome", "broadcast"], default="monochrome", help="Overlay theme")
    parser.add_argument("--attack-direction", type=str, choices=["auto", "left", "right"], default="auto", help="Attacking direction")
    parser.add_argument("--restart-type", type=str, choices=["open_play", "throw_in", "corner", "goal_kick"], default="open_play")
    parser.add_argument("--foot-mode", type=str, choices=["pose", "bottom_center", "leading_edge"], default="pose")
    parser.add_argument("--no-pose", action="store_true", help="Disable YOLOv8-pose Law 11 body-part estimation")
    parser.add_argument("--manual-calib", action="store_true", help="Launch OpenCV GUI for manual calibration")
    parser.add_argument("--pass-frame", type=int, default=-1, help="Manual pass frame override (-1 = auto)")
    parser.add_argument("--generate-sample", action="store_true", help="Generate synthetic benchmark clip")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap analyzed frames (0 = full video)")
    parser.add_argument("--freeze-sec", type=float, default=2.0, help="Freeze duration at pass moment (seconds)")
    parser.add_argument("--serve", action="store_true", help="Start Starlette API server for the Next.js web app")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="API server bind host")
    parser.add_argument("--port", type=int, default=8000, help="API server port")
    parser.add_argument("--ui", action="store_true", help="Launch legacy Streamlit dashboard")
    parser.add_argument("--gui", action="store_true", help="Launch OpenCV desktop reviewer")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = VARConfig.from_args(args)
    logger = setup_logger(config.log_level)

    if args.serve:
        import uvicorn

        logger.info("Starting pyvar API server at http://%s:%d", args.host, args.port)
        uvicorn.run("api.server:app", host=args.host, port=args.port, reload=False)
        return

    if args.generate_sample:
        out_sample = "data/sample_match.mp4"
        logger.info("Generating synthetic football match video at '%s'...", out_sample)
        generate_sample_match_video(output_path=out_sample)
        if not config.video_path:
            config.video_path = out_sample

    if args.ui:
        import subprocess

        subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/review.py"], check=False)
        return

    if args.gui or args.manual_calib:
        from ui.review import launch_opencv_review

        launch_opencv_review(config.video_path or "data/sample_match.mp4", config)
        return

    video_path = config.video_path
    if not video_path or not Path(video_path).exists():
        sample_path = "data/sample_match.mp4"
        logger.warning("Input video '%s' not found; generating sample at '%s'...", video_path, sample_path)
        generate_sample_match_video(output_path=sample_path)
        video_path = sample_path

    pipeline = VARPipeline(config)
    logger.info("Analyzing '%s' (preset=%s, stride=%d)...", video_path, config.detection.preset, config.stride)

    def _log_progress(stage: str, pct: float, msg: str, meta: dict) -> None:
        logger.info("[%s] %3d%%  %s", stage.upper(), int(round(pct * 100)), msg)

    analysis = pipeline.analyze_clip(video_path, max_frames=args.max_frames, progress_cb=_log_progress)
    logger.info(
        "Analysis done: %d frames in %.2fs | calibrated=%.0f%% | pass_candidates=%d | goal_events=%d",
        analysis["processed_frames"],
        analysis["elapsed_sec"],
        analysis["calibrated_frame_ratio"] * 100,
        len(analysis["pass_candidates"]),
        len(analysis["goal_events"]),
    )

    if args.pass_frame >= 0:
        pass_frame = args.pass_frame
    elif analysis["pass_candidates"]:
        pass_frame = int(analysis["pass_candidates"][0]["frame_index"])
        logger.info("Auto-selected top candidate pass frame: %d (conf=%.2f)", pass_frame, analysis["pass_candidates"][0]["confidence"])
    else:
        pass_frame = int(analysis["frames"][len(analysis["frames"]) // 2]["frame_index"]) if analysis["frames"] else 0

    payload, _ = pipeline.evaluate_frame_from_analysis(
        video_path=video_path,
        analysis=analysis,
        pass_frame=pass_frame,
        attack_direction=config.offside.attack_direction,
        restart_type=config.offside.restart_type,
        foot_mode=config.offside.foot_point_mode,
    )
    off = payload.get("offside") or {}
    logger.info("VAR Verdict: %s | Margin: %+.2fm | Error: +/-%.1fcm | %s",
                off.get("verdict"), off.get("margin_m", 0.0), off.get("margin_of_error_cm", 0.0), off.get("explanation", ""))

    out_mp4 = Path(config.output_path)
    out_png = out_mp4.parent / f"pyvar_decision_frame_{payload['frame_index']:04d}.png"
    out_json = out_mp4.parent / f"pyvar_report_{out_mp4.stem}.json"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    pipeline.export_annotated_video(
        video_path=video_path,
        analysis=analysis,
        output_mp4=out_mp4,
        decision_png=out_png,
        pass_frame=payload["frame_index"],
        offside_payload=payload,
        freeze_seconds=args.freeze_sec,
        progress_cb=_log_progress,
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": analysis["metadata"],
                "pass_candidates": analysis["pass_candidates"],
                "goal_events": analysis["goal_events"],
                "decision": payload,
            },
            f,
            indent=2,
        )
    logger.info("Exports ready:\n  Video:  %s\n  Image:  %s\n  Report: %s", out_mp4, out_png, out_json)


if __name__ == "__main__":
    main()

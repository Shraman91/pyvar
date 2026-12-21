"""Video I/O helpers with browser-compatible H.264 MP4 encoding via PyAV.

OpenCV's default 'mp4v' (MPEG-4 Part 2) does not play inside Chromium,
Firefox, or Safari <video> elements. H264VideoWriter encodes yuv420p
H.264 (libx264) with +faststart so uploaded and exported clips scrub
smoothly in the Next.js web application.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import logging
import cv2
import numpy as np

logger = logging.getLogger("pyvar.video_io")


@dataclass
class VideoMetadata:
    """Basic video stream metadata."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str = "unknown"


def probe_video(path: str | Path) -> VideoMetadata:
    """Read video resolution, FPS, frame count, duration, and codec safely."""
    p = str(path)
    codec = "unknown"
    try:
        import av

        with av.open(p) as container:
            vstream = container.streams.video[0]
            codec = vstream.codec_context.name or "unknown"
    except Exception:
        pass

    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = (frame_count / fps) if frame_count > 0 else 0.0
    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration,
        codec=codec,
    )


def ensure_even_dimensions(frame: np.ndarray) -> np.ndarray:
    """Pad/crop frame to even width and height required by yuv420p H.264."""
    h, w = frame.shape[:2]
    nh = h - (h % 2)
    nw = w - (w % 2)
    if nh == h and nw == w:
        return frame
    return frame[:nh, :nw]


class H264VideoWriter:
    """Browser-compatible H.264 MP4 writer using PyAV, with OpenCV fallback."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float = 30.0,
        crf: int = 22,
        preset: str = "fast",
    ):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.fps = float(fps) if fps > 0 else 30.0
        self._use_av = False
        self._container = None
        self._stream = None
        self._cv_writer = None
        self._frame_idx = 0

        try:
            import av
            from fractions import Fraction

            if "libx264" in av.codecs_available:
                self._container = av.open(
                    str(self.output_path),
                    mode="w",
                    options={"movflags": "+faststart"},
                )
                rate = Fraction(max(1, int(round(self.fps * 1000))), 1000).limit_denominator(10000)
                self._stream = self._container.add_stream("libx264", rate=rate)
                self._stream.width = self.width
                self._stream.height = self.height
                self._stream.pix_fmt = "yuv420p"
                self._stream.options = {"crf": str(crf), "preset": preset}
                self._use_av = True
                logger.debug("Using PyAV libx264 writer for %s", self.output_path)
        except Exception as exc:
            logger.warning("PyAV libx264 unavailable (%s); falling back to OpenCV mp4v", exc)

        if not self._use_av:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )

    def write(self, bgr_frame: np.ndarray) -> None:
        """Encode one BGR OpenCV frame."""
        frame = ensure_even_dimensions(bgr_frame)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

        if self._use_av and self._container is not None and self._stream is not None:
            import av

            video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
            for packet in self._stream.encode(video_frame):
                self._container.mux(packet)
            self._frame_idx += 1
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)
            self._frame_idx += 1

    def release(self) -> None:
        """Flush and close the underlying media container."""
        if self._use_av and self._container is not None and self._stream is not None:
            try:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            finally:
                self._container.close()
                self._container = None
                self._stream = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "H264VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def transcode_to_h264(src_path: str | Path, dst_path: str | Path, max_width: int = 1280) -> Path:
    """Transcode any OpenCV-readable video into a browser-playable H.264 MP4."""
    meta = probe_video(src_path)
    out_w, out_h = meta.width, meta.height
    if max_width > 0 and out_w > max_width:
        scale = max_width / float(out_w)
        out_w = max_width
        out_h = int(round(out_h * scale))
    out_w -= out_w % 2
    out_h -= out_h % 2

    cap = cv2.VideoCapture(str(src_path))
    with H264VideoWriter(dst_path, out_w, out_h, fps=meta.fps, crf=23, preset="veryfast") as writer:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    cap.release()
    return Path(dst_path)


def extract_frame_at(video_path: str | Path, frame_index: int) -> Optional[np.ndarray]:
    """Random-access a single BGR frame safely, clamping index to valid bounds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = max(0, min(int(frame_index), max(0, total - 1))) if total > 0 else max(0, int(frame_index))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

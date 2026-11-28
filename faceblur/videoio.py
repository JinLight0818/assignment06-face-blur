"""Video input validation, probing, and cross-platform output encoding."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoMetadata:
    """Probed video stream metadata."""

    path: Path
    width: int
    height: int
    fps: float
    fps_fraction: str | None
    reported_frames: int
    has_audio: bool
    duration_sec: float


def validate_model_and_output_paths(
    output_path: Path,
    model_path: Path,
    yunet_path: Path | None = None,
    use_hybrid: bool = True,
    allow_existing_output: bool = True,
) -> None:
    """Validate model files and output video path with explicit error messages."""
    if not model_path.exists():
        raise FileNotFoundError(f"FaceLandmarker model file is missing: '{model_path}'")
    if model_path.is_dir() or model_path.stat().st_size == 0:
        raise ValueError(f"FaceLandmarker model file is invalid or empty: '{model_path}'")

    if use_hybrid:
        if yunet_path is None or not yunet_path.exists():
            raise FileNotFoundError(f"YuNet model file is missing for hybrid mode: '{yunet_path}'")
        if yunet_path.is_dir() or yunet_path.stat().st_size == 0:
            raise ValueError(f"YuNet model file is invalid or empty: '{yunet_path}'")

    if output_path.exists() and output_path.is_dir():
        raise IsADirectoryError(
            f"Output path points to an existing directory, expected a video file: '{output_path}'"
        )
    if not allow_existing_output and output_path.exists():
        raise FileExistsError(
            f"Output file already exists (refusing to overwrite; pass --overwrite or use a new path): '{output_path}'"
        )

    parent = output_path.parent
    if parent.exists() and not parent.is_dir():
        raise NotADirectoryError(
            f"Cannot create output directory because parent is a file: '{parent}' (for '{output_path}')"
        )
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Cannot create output directory for '{output_path}': {exc}") from exc

    if not os.access(parent, os.W_OK):
        raise PermissionError(f"Output directory is not writable: '{parent}' (for '{output_path}')")


def validate_io_paths(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    yunet_path: Path | None = None,
    use_hybrid: bool = True,
) -> None:
    """Validate input, model, and output paths with explicit error messages."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: '{input_path}'")
    if input_path.is_dir():
        raise IsADirectoryError(f"Input path is a directory, expected a video file: '{input_path}'")
    if not os.access(input_path, os.R_OK):
        raise PermissionError(f"Input video is not readable: '{input_path}'")

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            f"Refusing to overwrite input video '{input_path}' with output path '{output_path}'."
        )
    validate_model_and_output_paths(
        output_path=output_path,
        model_path=model_path,
        yunet_path=yunet_path,
        use_hybrid=use_hybrid,
        allow_existing_output=True,
    )


def probe_video(path: Path) -> VideoMetadata:
    """Probe video stream dimensions, FPS, audio presence, and duration."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV VideoCapture could not open input video: '{path}'")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Input video has invalid frame dimensions ({width}x{height}): '{path}'")

    fps_fraction: str | None = None
    has_audio = False
    duration_sec = (reported_frames / fps) if (fps > 0 and reported_frames > 0) else 0.0

    if shutil.which("ffprobe"):
        try:
            raw = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(path),
                ],
                text=True,
                stderr=subprocess.PIPE,
            )
            info = json.loads(raw)
            streams = info.get("streams", [])
            vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            if vstream:
                rate_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate")
                if rate_str and "/" in rate_str and rate_str != "0/0":
                    num_s, den_s = rate_str.split("/", 1)
                    num, den = float(num_s), float(den_s)
                    if den > 0 and num > 0:
                        fps = num / den
                        fps_fraction = rate_str
            fmt_dur = info.get("format", {}).get("duration")
            if fmt_dur:
                duration_sec = float(fmt_dur)
        except (subprocess.SubprocessError, ValueError, KeyError):
            pass

    if fps <= 0.0:
        fps = 30.0

    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        fps_fraction=fps_fraction,
        reported_frames=reported_frames,
        has_audio=has_audio,
        duration_sec=duration_sec,
    )


def iter_video_frames(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, bgr_frame) sequentially from OpenCV VideoCapture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file for reading: '{path}'")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()
    if idx == 0:
        raise RuntimeError(f"No readable video frames found in '{path}'")


class VideoWriterWrapper:
    """Unified video writer supporting FFmpeg (H.264) and OpenCV VideoWriter."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float,
        fps_fraction: str | None = None,
        backend: str = "auto",
        fourcc: str = "mp4v",
        crf: int = 18,
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frames_written = 0

        if backend == "auto":
            chosen = "ffmpeg" if shutil.which("ffmpeg") else "opencv"
        elif backend in {"ffmpeg", "opencv"}:
            chosen = backend
        else:
            raise ValueError(f"Unsupported writer backend: {backend}")

        if chosen == "ffmpeg" and not shutil.which("ffmpeg"):
            raise RuntimeError(f"FFmpeg writer requested for '{path}', but 'ffmpeg' was not found.")

        self.backend = chosen
        self._cv_writer = None
        self._proc = None

        if self.backend == "ffmpeg":
            rate_arg = fps_fraction if fps_fraction else f"{self.fps:.6f}"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                rate_arg,
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except OSError as exc:
                raise RuntimeError(f"Cannot launch FFmpeg for output '{self.path}': {exc}") from exc
        else:
            if len(fourcc) != 4:
                raise ValueError(f"Invalid FourCC code '{fourcc}' for output '{self.path}'")
            writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*fourcc),
                self.fps,
                (self.width, self.height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"Cannot open OpenCV VideoWriter for output '{self.path}' "
                    f"(codec={fourcc}, size={self.width}x{self.height}, fps={self.fps:.3f})"
                )
            self._cv_writer = writer

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            raise ValueError(
                f"Frame dimensions {frame_bgr.shape[1]}x{frame_bgr.shape[0]} do not match "
                f"writer dimensions {self.width}x{self.height} for '{self.path}'"
            )
        if self.backend == "ffmpeg":
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame_bgr, dtype=np.uint8).tobytes())
            except BrokenPipeError as exc:
                stderr = (
                    self._proc.stderr.read().decode("utf-8", "replace")
                    if self._proc.stderr
                    else ""
                )
                raise RuntimeError(
                    f"Cannot write frame to output '{self.path}' (FFmpeg pipe closed): {stderr}"
                ) from exc
        else:
            assert self._cv_writer is not None
            self._cv_writer.write(frame_bgr)
        self.frames_written += 1

    def close(self) -> None:
        if self.backend == "ffmpeg" and self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except BrokenPipeError:
                    pass
            stderr = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            code = self._proc.wait()
            self._proc = None
            if code != 0:
                raise RuntimeError(
                    f"FFmpeg failed while writing output '{self.path}' (exit={code}): {stderr.strip()}"
                )
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> VideoWriterWrapper:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

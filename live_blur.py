#!/usr/bin/env python3
"""Live webcam face contour blurring with preview window and MP4 recording."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from faceblur.blur import (
    apply_face_blur,
    check_features_inside_mask,
    count_changed_outside_mask,
)
from faceblur.landmarks import DEFAULT_NUM_FACES, FaceLandmarkDetector
from faceblur.videoio import (
    VideoWriterWrapper,
    probe_video,
    validate_model_and_output_paths,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "face_landmarker.task"
DEFAULT_YUNET = PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
WINDOW_NAME = "Assignment 6 - Live Face Blur (press q to finish)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read webcam frames, blur detected faces along outer contours, preview live, and save MP4."
    )
    parser.add_argument(
        "--camera",
        "-c",
        default="0",
        help="Camera index (e.g. 0) or OpenCV video device path (default: 0).",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output MP4 file path (must not already exist unless --overwrite is passed).",
    )
    parser.add_argument(
        "--mode",
        choices=("contour", "rect"),
        default="contour",
        help="Mask shape: 'contour' (outer face contour) or 'rect' (bounding rectangle).",
    )
    parser.add_argument(
        "--detector",
        choices=("hybrid", "mediapipe"),
        default="hybrid",
        help="Detection backend: 'hybrid' (MediaPipe + YuNet ROI/fallback) or 'mediapipe'.",
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to face_landmarker.task.")
    parser.add_argument("--yunet-model", default=str(DEFAULT_YUNET), help="Path to YuNet ONNX model.")
    parser.add_argument("--num-faces", type=int, default=DEFAULT_NUM_FACES, help="Max faces per frame.")
    parser.add_argument("--blur-factor", type=float, default=1.8, help="Gaussian kernel scale factor.")
    parser.add_argument("--feather-frac", type=float, default=0.08, help="Inner-mask edge feather fraction.")
    parser.add_argument("--min-confidence", type=float, default=0.45, help="Minimum MediaPipe confidence.")
    parser.add_argument(
        "--yunet-fallback-threshold",
        type=float,
        default=0.70,
        help="Minimum YuNet score for anatomical fallback contour (<=0 disables).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Target output MP4 CFR FPS (<=0 uses camera FPS or 25.0; paced by real capture timestamps).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Horizontally flip frames so both preview and recorded MP4 use mirror orientation.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file.")
    parser.add_argument("--writer", choices=("auto", "ffmpeg", "opencv"), default="auto", help="Writer backend.")
    parser.add_argument("--verify-outside-mask", action="store_true", help="Verify 0 pixels change outside masks.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window (for headless tests).")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for automated runs.")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Optional wall-clock duration limit.")
    parser.add_argument("--save-stats", default="", help="Optional JSON path to save live run statistics.")
    return parser


def _parse_camera_source(raw: str) -> int | str:
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    if text.startswith("-") and text[1:].isdigit():
        raise ValueError(f"Invalid negative camera index: '{raw}'. Pass a non-negative index such as 0.")
    return text


def _draw_preview_hud(frame_bgr: np.ndarray, fps: float, faces: int, elapsed: float, mirrored: bool) -> np.ndarray:
    """Return a copy annotated for display without modifying recorded MP4 pixels."""
    hud = frame_bgr.copy()
    orient = "mirror" if mirrored else "native"
    text = f"FPS: {fps:4.1f} | Faces: {faces} | {elapsed:4.1f}s | {orient} | Press 'q' to quit"
    cv2.rectangle(hud, (8, 8), (min(hud.shape[1] - 8, 632), 36), (20, 20, 20), -1)
    cv2.putText(hud, text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    return hud


def run_live_blur(args: argparse.Namespace) -> dict:
    output_path = Path(args.output)
    model_path = Path(args.model)
    yunet_path = Path(args.yunet_model)
    use_hybrid = args.detector == "hybrid"

    camera_source = _parse_camera_source(args.camera)
    validate_model_and_output_paths(
        output_path=output_path,
        model_path=model_path,
        yunet_path=yunet_path,
        use_hybrid=use_hybrid,
        allow_existing_output=bool(args.overwrite),
    )

    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera source '{args.camera}'. Check webcam connection, permissions, or --camera index."
        )

    writer: VideoWriterWrapper | None = None
    window_created = False
    frames_read = 0
    zero_face_frames = 0
    face_counts: Counter[int] = Counter()
    source_counts: Counter[str] = Counter()
    max_outside_changed = 0
    outside_feature_hits = {"eyes": 0, "brows": 0, "nose": 0, "lips": 0}
    width = 0
    height = 0
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    chosen_fps = float(args.fps)
    if chosen_fps <= 0.0:
        chosen_fps = round(reported_fps, 3) if 5.0 <= reported_fps <= 60.0 else 25.0
    max_hold_slots = max(1, int(round(chosen_fps * 2.0)))

    prev_processed: np.ndarray | None = None
    slots_written = 0
    t_loop_start = time.perf_counter()
    t_cap0: float | None = None

    def pad_to_elapsed(elapsed_sec: float) -> None:
        nonlocal slots_written
        if writer is None or prev_processed is None:
            return
        target_slot = int(round(max(0.0, elapsed_sec) * chosen_fps))
        needed = min(max_hold_slots, max(0, target_slot - slots_written))
        for _ in range(needed):
            writer.write(prev_processed)
            slots_written += 1

    try:
        with FaceLandmarkDetector(
            model_path=model_path,
            detector_mode=args.detector,
            yunet_path=yunet_path if use_hybrid else None,
            num_faces=args.num_faces,
            min_confidence=args.min_confidence,
            yunet_fallback_threshold=args.yunet_fallback_threshold,
            running_mode="video",
        ) as detector:
            if not args.no_display:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                window_created = True

            t_loop_start = time.perf_counter()
            prev_t = t_loop_start
            smooth_fps = reported_fps if 5.0 <= reported_fps <= 60.0 else chosen_fps
            while True:
                if args.max_frames > 0 and frames_read >= args.max_frames:
                    break
                elapsed_limit = (time.perf_counter() - t_cap0) if t_cap0 is not None else 0.0
                if args.max_seconds > 0.0 and frames_read > 0 and elapsed_limit >= args.max_seconds:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    if frames_read == 0:
                        raise RuntimeError(
                            f"Opened camera '{args.camera}', but could not read an initial frame."
                        )
                    break

                read_now = time.perf_counter()
                if t_cap0 is None:
                    t_cap0 = read_now
                    prev_t = read_now
                cap_elapsed = read_now - t_cap0

                if args.mirror:
                    frame = cv2.flip(frame, 1)

                height, width = frame.shape[:2]
                if writer is None:
                    writer = VideoWriterWrapper(
                        path=output_path,
                        width=width,
                        height=height,
                        fps=chosen_fps,
                        backend=args.writer,
                    )

                # Fill real elapsed time since previous capture with previous frame to prevent slow/fast drift.
                pad_to_elapsed(cap_elapsed)

                dt = max(1e-4, read_now - prev_t)
                prev_t = read_now
                if frames_read > 0:
                    smooth_fps = 0.8 * smooth_fps + 0.2 * (1.0 / dt)

                ts_ms = max(0, int(round(cap_elapsed * 1000.0)))
                detections = detector.detect_frame(frame, timestamp_ms=ts_ms)
                processed, mask_union, _ = apply_face_blur(
                    frame_bgr=frame,
                    detections=detections,
                    mode=args.mode,
                    blur_factor=args.blur_factor,
                    feather_frac=args.feather_frac,
                )

                if args.verify_outside_mask:
                    changed_out, _ = count_changed_outside_mask(frame, processed, mask_union)
                    max_outside_changed = max(max_outside_changed, changed_out)
                    if changed_out != 0:
                        raise RuntimeError(
                            f"Integrity violation at frame {frames_read}: {changed_out} pixels changed outside mask"
                        )
                    if detections and args.mode == "contour":
                        hits = check_features_inside_mask(detections, mask_union, width, height)
                        for k, v in hits.items():
                            outside_feature_hits[k] += v

                frame_slot = int(round(cap_elapsed * chosen_fps))
                if slots_written == 0 or frame_slot >= slots_written:
                    writer.write(processed)
                    slots_written += 1
                prev_processed = processed

                frames_read += 1
                n_faces = len(detections)
                face_counts[n_faces] += 1
                if n_faces == 0:
                    zero_face_frames += 1
                for det in detections:
                    source_counts[det.source] += 1

                if not args.no_display:
                    hud = _draw_preview_hud(processed, smooth_fps, n_faces, cap_elapsed, args.mirror)
                    cv2.imshow(WINDOW_NAME, hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
    except KeyboardInterrupt:
        pass
    finally:
        end_now = time.perf_counter()
        capture_elapsed = max(1e-6, end_now - t_cap0) if t_cap0 is not None else 0.0
        total_elapsed = max(1e-6, end_now - t_loop_start)
        if frames_read > 0 and writer is not None and prev_processed is not None:
            pad_to_elapsed(capture_elapsed)
        if writer is not None:
            writer.close()
        cap.release()
        if window_created:
            cv2.destroyAllWindows()

    out_meta = probe_video(output_path)
    proc_fps = round(frames_read / max(1e-6, capture_elapsed), 2) if capture_elapsed > 0 else 0.0
    stats = {
        "camera": str(args.camera),
        "output": str(output_path),
        "mode": args.mode,
        "detector": args.detector,
        "mirrored": bool(args.mirror),
        "writer_backend": writer.backend if writer else args.writer,
        "width": out_meta.width,
        "height": out_meta.height,
        "camera_reported_fps": round(reported_fps, 3),
        "processing_fps": proc_fps,
        "effective_fps": proc_fps,
        "output_fps": round(out_meta.fps, 3),
        "frames_processed": frames_read,
        "frames_written": writer.frames_written if writer else slots_written,
        "capture_elapsed_sec": round(capture_elapsed, 3),
        "wall_elapsed_sec": round(total_elapsed, 2),
        "output_duration_sec": round(out_meta.duration_sec, 3),
        "face_count_histogram": {str(k): v for k, v in sorted(face_counts.items())},
        "zero_face_frames": zero_face_frames,
        "source_counts": dict(sorted(source_counts.items())),
        "outside_mask_verified": bool(args.verify_outside_mask),
        "max_outside_pixels_changed": max_outside_changed,
        "outside_feature_hits": outside_feature_hits if args.verify_outside_mask else None,
    }
    if args.save_stats:
        sp = Path(args.save_stats)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        stats = run_live_blur(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

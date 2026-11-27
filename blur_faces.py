#!/usr/bin/env python3
"""Blur every detected human face along its outer facial contour in a video."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from faceblur.blur import (
    apply_face_blur,
    check_features_inside_mask,
    count_changed_outside_mask,
)
from faceblur.landmarks import DEFAULT_NUM_FACES, FaceLandmarkDetector
from faceblur.videoio import (
    VideoWriterWrapper,
    iter_video_frames,
    probe_video,
    validate_io_paths,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "face_landmarker.task"
DEFAULT_YUNET = PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect facial landmarks and apply Gaussian blur inside each face's outer contour."
    )
    parser.add_argument("--input", "-i", required=True, help="Input video file path.")
    parser.add_argument("--output", "-o", required=True, help="Output video file path.")
    parser.add_argument(
        "--mode",
        choices=("contour", "rect"),
        default="contour",
        help="Mask shape: 'contour' (outer face contour) or 'rect' (axis-aligned baseline).",
    )
    parser.add_argument(
        "--detector",
        choices=("hybrid", "mediapipe"),
        default="hybrid",
        help="Detection backend: 'hybrid' (MediaPipe VIDEO + YuNet ROI) or 'mediapipe' (VIDEO only).",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help=f"Path to MediaPipe face_landmarker.task (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--yunet-model",
        default=str(DEFAULT_YUNET),
        help=f"Path to OpenCV YuNet ONNX model for hybrid mode (default: {DEFAULT_YUNET}).",
    )
    parser.add_argument(
        "--num-faces",
        type=int,
        default=DEFAULT_NUM_FACES,
        help=f"Maximum faces per frame for MediaPipe FaceLandmarker (default: {DEFAULT_NUM_FACES}).",
    )
    parser.add_argument(
        "--blur-factor",
        type=float,
        default=1.8,
        help="Gaussian kernel scale factor (kernel = face_dim / factor; smaller = stronger blur).",
    )
    parser.add_argument(
        "--feather-frac",
        type=float,
        default=0.08,
        help="Inner-mask edge feather fraction relative to min(face_w, face_h) (0 disables).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.45,
        help="Minimum MediaPipe face detection/presence/tracking confidence [0..1].",
    )
    parser.add_argument(
        "--yunet-fallback-threshold",
        type=float,
        default=0.70,
        help="Minimum YuNet score to build anatomical fallback contour when FaceLandmarker fails (<=0 disables).",
    )
    parser.add_argument(
        "--writer",
        choices=("auto", "ffmpeg", "opencv"),
        default="auto",
        help="Output video writer backend (default: auto -> ffmpeg H.264 if installed, else opencv).",
    )
    parser.add_argument(
        "--verify-outside-mask",
        action="store_true",
        help="Verify on every frame before encoding that 0 pixels changed outside face masks.",
    )
    parser.add_argument(
        "--save-stats",
        default="",
        help="Optional JSON path to save per-run statistics and frame counts.",
    )
    return parser


def process_video(args: argparse.Namespace) -> dict:
    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)
    yunet_path = Path(args.yunet_model)
    use_hybrid = args.detector == "hybrid"

    validate_io_paths(
        input_path=input_path,
        output_path=output_path,
        model_path=model_path,
        yunet_path=yunet_path,
        use_hybrid=use_hybrid,
    )
    meta = probe_video(input_path)

    face_counts: Counter[int] = Counter()
    source_counts: Counter[str] = Counter()
    total_face_instances = 0
    total_mask_pixels = 0
    total_rect_pixels = 0
    max_outside_changed = 0
    outside_feature_hits = {"eyes": 0, "brows": 0, "nose": 0, "lips": 0}
    frames_read = 0

    t_start = time.perf_counter()
    with FaceLandmarkDetector(
        model_path=model_path,
        detector_mode=args.detector,
        yunet_path=yunet_path if use_hybrid else None,
        num_faces=args.num_faces,
        min_confidence=args.min_confidence,
        yunet_fallback_threshold=args.yunet_fallback_threshold,
        running_mode="video",
    ) as detector, VideoWriterWrapper(
        path=output_path,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        fps_fraction=meta.fps_fraction,
        backend=args.writer,
    ) as writer:
        for idx, frame in iter_video_frames(input_path):
            ts_ms = int(round(idx * 1000.0 / meta.fps))
            detections = detector.detect_frame(frame, timestamp_ms=ts_ms)
            processed, mask_union, fstats = apply_face_blur(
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
                        f"Integrity violation at frame {idx}: {changed_out} pixels changed outside mask"
                    )
                if detections and args.mode == "contour":
                    hits = check_features_inside_mask(detections, mask_union, meta.width, meta.height)
                    for k, v in hits.items():
                        outside_feature_hits[k] += v

            writer.write(processed)
            frames_read += 1
            n_faces = len(detections)
            face_counts[n_faces] += 1
            for det in detections:
                source_counts[det.source] += 1
            total_face_instances += n_faces
            total_mask_pixels += fstats.mask_pixels
            total_rect_pixels += fstats.rect_pixels

            if frames_read % 150 == 0:
                print(
                    f"[{frames_read}] processed (fps_in={meta.fps:.2f}, faces_so_far={total_face_instances})",
                    file=sys.stderr,
                )

    elapsed = time.perf_counter() - t_start
    out_meta = probe_video(output_path)

    stats = {
        "input": str(input_path),
        "output": str(output_path),
        "mode": args.mode,
        "detector": args.detector,
        "writer_backend": writer.backend,
        "num_faces_limit": args.num_faces,
        "blur_factor": args.blur_factor,
        "feather_frac": args.feather_frac,
        "input_width": meta.width,
        "input_height": meta.height,
        "input_fps": round(meta.fps, 6),
        "input_fps_fraction": meta.fps_fraction,
        "input_has_audio": meta.has_audio,
        "output_width": out_meta.width,
        "output_height": out_meta.height,
        "output_fps": round(out_meta.fps, 6),
        "output_has_audio": out_meta.has_audio,
        "frames_read": frames_read,
        "frames_written": writer.frames_written,
        "input_duration_sec": round(meta.duration_sec, 3),
        "output_duration_sec": round(out_meta.duration_sec, 3),
        "total_face_instances": total_face_instances,
        "face_count_histogram": {str(k): v for k, v in sorted(face_counts.items())},
        "source_counts": dict(sorted(source_counts.items())),
        "total_mask_pixels": total_mask_pixels,
        "total_rect_pixels": total_rect_pixels,
        "outside_mask_verified": bool(args.verify_outside_mask),
        "max_outside_pixels_changed": max_outside_changed,
        "outside_feature_hits": outside_feature_hits if args.verify_outside_mask else None,
        "elapsed_sec": round(elapsed, 2),
        "processing_fps": round(frames_read / max(1e-6, elapsed), 2),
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
        stats = process_video(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

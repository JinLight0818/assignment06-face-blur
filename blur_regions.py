#!/usr/bin/env python3
"""Track and blur arbitrary 4-corner planar regions (e.g., ID text, whiteboard notes) in video."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from faceblur.blur import apply_face_blur, count_changed_outside_mask
from faceblur.region_tracker import (
    PlanarRegionTracker,
    parse_quad_spec,
    select_quad_interactive,
)
from faceblur.videoio import VideoWriterWrapper, iter_video_frames, probe_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Blur an arbitrary 4-corner region tracked frame-by-frame across rotation, scale, and occlusion."
    )
    parser.add_argument("--input", "-i", required=True, help="Input video file path.")
    parser.add_argument("--output", "-o", required=True, help="Output MP4 video file path.")
    parser.add_argument(
        "--quad",
        default="",
        help="Initial 4 corners 'x1,y1,x2,y2,x3,y3,x4,y4' on frame 0 (omit for interactive mouse selection).",
    )
    parser.add_argument(
        "--quad-at",
        action="append",
        default=[],
        help="Optional re-anchor keyframe 'frame_idx:x1,y1,x2,y2,x3,y3,x4,y4' (repeatable).",
    )
    parser.add_argument(
        "--reselect-on-lost",
        action="store_true",
        help="In interactive mode, open mouse-picker if tracker loses target.",
    )
    parser.add_argument(
        "--reselect-after-lost",
        type=int,
        default=6,
        help="Wait this many consecutive lost frames before prompting interactive reselection (default: 6).",
    )
    parser.add_argument("--track-expand", type=float, default=0.35, help="Context expansion around quad for tracking.")
    parser.add_argument("--ncc-threshold", type=float, default=0.42, help="Template NCC threshold for occlusion/exit.")
    parser.add_argument("--min-sift-inliers", type=int, default=8, help="Minimum SIFT RANSAC inliers.")
    parser.add_argument("--blur-factor", type=float, default=1.1, help="Gaussian kernel scale factor (smaller=stronger).")
    parser.add_argument("--feather-frac", type=float, default=0.04, help="Inner-mask feather fraction (0=sharp edge).")
    parser.add_argument("--writer", choices=("auto", "ffmpeg", "opencv"), default="auto", help="Video writer backend.")
    parser.add_argument("--verify-outside-mask", action="store_true", help="Verify 0 pixels changed outside masks.")
    parser.add_argument("--save-stats", default="", help="Optional JSON path to save run summary.")
    parser.add_argument("--save-track-csv", default="", help="Optional CSV path to save per-frame tracking telemetry.")
    return parser


def _validate_paths(input_path: Path, output_path: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: '{input_path}'")
    if input_path.is_dir():
        raise IsADirectoryError(f"Input path is a directory, expected a video file: '{input_path}'")
    if not os.access(input_path, os.R_OK):
        raise PermissionError(f"Input video is not readable: '{input_path}'")
    if input_path.resolve() == output_path.resolve():
        raise ValueError(f"Refusing to overwrite input video '{input_path}' with output path '{output_path}'.")
    if output_path.exists() and output_path.is_dir():
        raise IsADirectoryError(f"Output path points to a directory: '{output_path}'")
    parent = output_path.parent
    if parent.exists() and not parent.is_dir():
        raise NotADirectoryError(f"Output parent is a file, not directory: '{parent}'")
    parent.mkdir(parents=True, exist_ok=True)


def _parse_quad_at(items: list[str]) -> dict[int, object]:
    out = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Expected 'frame_idx:x1,y1..x4,y4' for --quad-at, got '{item}'")
        idx_s, quad_s = item.split(":", 1)
        out[int(idx_s.strip())] = parse_quad_spec(quad_s)
    return out


def process_region_video(args: argparse.Namespace) -> dict:
    input_path = Path(args.input)
    output_path = Path(args.output)
    _validate_paths(input_path, output_path)
    meta = probe_video(input_path)
    quad_keyframes = _parse_quad_at(args.quad_at)

    frames_iter = iter_video_frames(input_path)
    first_idx, first_frame = next(frames_iter)
    assert first_idx == 0

    if args.quad:
        init_quad = parse_quad_spec(args.quad)
    elif 0 in quad_keyframes:
        init_quad = quad_keyframes[0]
    else:
        init_quad = select_quad_interactive(first_frame, "Select 4 corners on frame 0")
        if init_quad is None:
            raise RuntimeError("No initial 4-corner region was selected.")

    reselect_cb = None
    if args.reselect_on_lost:
        lost_streak = 0

        def _cb(frame_bgr, fidx):
            nonlocal lost_streak
            lost_streak += 1
            if lost_streak >= args.reselect_after_lost:
                picked = select_quad_interactive(frame_bgr, f"Re-select 4 corners (frame {fidx})")
                lost_streak = 0
                return picked
            return None

        reselect_cb = _cb

    tracker = PlanarRegionTracker(
        initial_frame_bgr=first_frame,
        initial_quad=init_quad,
        track_expand=args.track_expand,
        ncc_threshold=args.ncc_threshold,
        min_sift_inliers=args.min_sift_inliers,
        reselect_fn=reselect_cb,
    )

    rows_csv: list[list] = []
    tracked_frames = 0
    lost_frames = 0
    total_mask_pixels = 0
    total_rect_pixels = 0
    max_outside_changed = 0
    method_counts: dict[str, int] = {}
    frames_read = 0

    t0 = time.perf_counter()
    with VideoWriterWrapper(
        path=output_path,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        fps_fraction=meta.fps_fraction,
        backend=args.writer,
    ) as writer:
        def handle_frame(fidx: int, frame_bgr) -> None:
            nonlocal tracked_frames, lost_frames, total_mask_pixels, total_rect_pixels, max_outside_changed, frames_read
            if fidx in quad_keyframes and fidx > 0:
                step = tracker.reanchor(frame_bgr, quad_keyframes[fidx], fidx)
            else:
                step = tracker.update(frame_bgr, fidx)

            dets = [step.detection] if (step.visible and step.detection is not None) else []
            processed, mask_union, fstats = apply_face_blur(
                frame_bgr=frame_bgr,
                detections=dets,
                mode="contour",
                blur_factor=args.blur_factor,
                feather_frac=args.feather_frac,
            )

            if args.verify_outside_mask:
                changed_out, _ = count_changed_outside_mask(frame_bgr, processed, mask_union)
                max_outside_changed = max(max_outside_changed, changed_out)
                if changed_out != 0:
                    raise RuntimeError(
                        f"Integrity violation at frame {fidx}: {changed_out} pixels changed outside mask"
                    )

            writer.write(processed)
            frames_read += 1
            if step.visible:
                tracked_frames += 1
            else:
                lost_frames += 1
            method_counts[step.method] = method_counts.get(step.method, 0) + 1
            total_mask_pixels += fstats.mask_pixels
            total_rect_pixels += fstats.rect_pixels

            q_flat = step.quad.reshape(-1).round(1).tolist() if step.quad is not None else [None] * 8
            rows_csv.append([
                fidx,
                round(fidx / meta.fps, 3),
                int(step.visible),
                step.method,
                step.ncc,
                step.inliers,
                step.visible_area_frac,
                int(step.reselected),
                fstats.mask_pixels,
                *q_flat,
            ])

        handle_frame(0, first_frame)
        for fidx, frame in frames_iter:
            handle_frame(fidx, frame)

    elapsed = time.perf_counter() - t0
    out_meta = probe_video(output_path)

    if args.save_track_csv:
        cp = Path(args.save_track_csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("w", newline="", encoding="utf-8") as fh:
            w_csv = csv.writer(fh)
            w_csv.writerow([
                "frame_idx", "time_sec", "visible", "method", "ncc", "inliers",
                "visible_area_frac", "reselected", "mask_pixels",
                "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
            ])
            w_csv.writerows(rows_csv)

    stats = {
        "input": str(input_path),
        "output": str(output_path),
        "input_width": meta.width,
        "input_height": meta.height,
        "input_fps": round(meta.fps, 6),
        "output_width": out_meta.width,
        "output_height": out_meta.height,
        "output_fps": round(out_meta.fps, 6),
        "frames_read": frames_read,
        "frames_written": writer.frames_written,
        "output_duration_sec": round(out_meta.duration_sec, 3),
        "tracked_frames": tracked_frames,
        "lost_frames": lost_frames,
        "reselect_events": tracker.reselect_events,
        "method_counts": method_counts,
        "total_mask_pixels": total_mask_pixels,
        "total_rect_pixels": total_rect_pixels,
        "outside_mask_verified": bool(args.verify_outside_mask),
        "max_outside_pixels_changed": max_outside_changed,
        "elapsed_sec": round(elapsed, 2),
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
        stats = process_region_video(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

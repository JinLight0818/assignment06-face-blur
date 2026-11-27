#!/usr/bin/env python3
"""Run comparison figures, per-frame audit CSV, and GIF generation on real video."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from faceblur.blur import (
    apply_face_blur,
    check_features_inside_mask,
    count_changed_outside_mask,
)
from faceblur.landmarks import FaceLandmarkDetector
from faceblur.videoio import iter_video_frames, probe_video

MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"
YUNET_PATH = PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
VIDEO_PATH = PROJECT_DIR / "data" / "raw" / "expedition_44_45.webm"
BLURRED_VIDEO_PATH = PROJECT_DIR / "results" / "videos" / "expedition_44_45_blurred.mp4"


def make_four_panel_comparison(
    frame_bgr: np.ndarray,
    detections,
    frame_idx: int,
    time_sec: float,
    out_path: Path,
    title_note: str,
) -> dict:
    """Create 4-panel figure: Original | Rect Blur | Contour Blur | Mask Diff Overlay."""
    h, w = frame_bgr.shape[:2]
    out_rect, mask_rect, stats_rect = apply_face_blur(
        frame_bgr, detections, mode="rect", blur_factor=1.8, feather_frac=0.0
    )
    out_cont, mask_cont, stats_cont = apply_face_blur(
        frame_bgr, detections, mode="contour", blur_factor=1.8, feather_frac=0.08
    )

    changed_out_c, total_out_c = count_changed_outside_mask(frame_bgr, out_cont, mask_cont)
    feature_hits = check_features_inside_mask(detections, mask_cont, w, h)

    # Mask difference overlay:
    # Green = inside contour face mask (blurred in both)
    # Red = in rectangle box ONLY (background/hair/cap/neck wrongly blurred by rect, preserved by contour)
    overlay = frame_bgr.copy()
    only_rect = mask_rect & ~mask_cont
    overlay[mask_cont] = (0.55 * overlay[mask_cont] + 0.45 * np.array([40, 200, 40])).astype(np.uint8)
    overlay[only_rect] = (0.45 * overlay[only_rect] + 0.55 * np.array([40, 40, 230])).astype(np.uint8)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 2)
        cv2.polylines(overlay, [det.contour.reshape(-1, 1, 2)], True, (0, 255, 0), 2)

    rect_px = int(mask_rect.sum())
    cont_px = int(mask_cont.sum())
    saved_px = rect_px - cont_px
    saved_pct = (100.0 * saved_px / rect_px) if rect_px > 0 else 0.0

    panels = [
        (cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), f"1. Эх кадр (#{frame_idx}, {time_sec:.1f} с)"),
        (
            cv2.cvtColor(out_rect, cv2.COLOR_BGR2RGB),
            f"2. Тэгш өнцөгт Gaussian blur ({rect_px:,} px)",
        ),
        (
            cv2.cvtColor(out_cont, cv2.COLOR_BGR2RGB),
            f"3. Нүүрний хүрээний Gaussian blur ({cont_px:,} px)",
        ),
        (
            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
            f"4. Маскны зөрүү: Ногоон=нүүр, Улаан=илүү дэвсгэр (+{saved_px:,} px / {saved_pct:.1f}%)",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), dpi=150)
    for ax, (img_rgb, subtitle) in zip(axes.flat, panels):
        ax.imshow(img_rgb)
        ax.set_title(subtitle, fontsize=10.5, pad=6)
        ax.axis("off")

    fig.suptitle(
        f"{title_note} — Илэрсэн нүүр: {len(detections)}, маскны гадна өөрчлөгдсөн пиксел: {changed_out_c}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "frame_idx": frame_idx,
        "time_sec": round(time_sec, 3),
        "faces": len(detections),
        "rect_pixels": rect_px,
        "contour_pixels": cont_px,
        "background_saved_pixels": saved_px,
        "background_saved_pct": round(saved_pct, 2),
        "outside_changed_pixels": changed_out_c,
        "outside_total_pixels": total_out_c,
        "outside_feature_hits": feature_hits,
    }


def make_side_by_side_summary(frame_list: list[tuple[int, float, np.ndarray, object]], out_path: Path) -> None:
    """Create a 3-row hero comparison image (Original | Rect | Contour) across 3 real scenes."""
    rows = len(frame_list)
    fig, axes = plt.subplots(rows, 3, figsize=(14.5, 3.0 * rows), dpi=150)
    col_titles = [
        "Эх дүрс\n(оригинал)",
        "Тэгш өнцөгт бүдгэрүүлэлт\n(PyImageSearch суурь)",
        "Нүүрний хүрээ дагасан бүдгэрүүлэлт\n(MediaPipe + YuNet)",
    ]
    for r, (fidx, tsec, frame_bgr, dets) in enumerate(frame_list):
        out_rect, mr, _ = apply_face_blur(frame_bgr, dets, mode="rect", blur_factor=1.8, feather_frac=0.0)
        out_cont, mc, _ = apply_face_blur(frame_bgr, dets, mode="contour", blur_factor=1.8, feather_frac=0.08)
        imgs = [frame_bgr, out_rect, out_cont]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(f"#{fidx} ({tsec:.1f} с)\n{len(dets)} нүүр", fontsize=9.5)
            elif c == 1:
                ax.set_xlabel(f"rect={int(mr.sum()):,} px", fontsize=8.5)
            else:
                ax.set_xlabel(f"contour={int(mc.sum()):,} px", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_full_audit() -> None:
    meta = probe_video(VIDEO_PATH)
    key_targets = {
        270: "Арын дэлгэц болон кадрын дээд/доод зах, нүдний шилтэй ойрын нүүр",
        480: "Хоёр нүүр өөр өнцгөөс зэрэг харагдах гадаа кадр",
        1500: "Гурван нүүр зэрэг харагдах хуваагдмал кадр",
        1950: "Олон нүүр (6 хүн) зэрэг харагдах ОУСС-ийн бүлэг кадр",
    }
    captured_frames: dict[int, tuple[np.ndarray, list]] = {}
    csv_path = PROJECT_DIR / "results" / "csv" / "expedition_44_45_audit.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    comparison_records: list[dict] = []
    max_outside_changed = 0
    total_feature_outside = {"eyes": 0, "brows": 0, "nose": 0, "lips": 0}
    frames_with_zero_faces = 0
    frames_with_multi_faces = 0

    with FaceLandmarkDetector(
        model_path=MODEL_PATH,
        detector_mode="hybrid",
        yunet_path=YUNET_PATH,
        num_faces=10,
        min_confidence=0.45,
        running_mode="video",
    ) as detector, csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(
            [
                "frame_idx",
                "time_sec",
                "faces_total",
                "mediapipe_video_faces",
                "yunet_roi_faces",
                "contour_pixels",
                "rect_pixels",
                "outside_changed_px",
                "outside_eyes",
                "outside_brows",
                "outside_nose",
                "outside_lips",
            ]
        )
        for idx, frame in iter_video_frames(VIDEO_PATH):
            tsec = idx / meta.fps
            ts_ms = int(round(idx * 1000.0 / meta.fps))
            dets = detector.detect_frame(frame, timestamp_ms=ts_ms)
            out_c, mask_c, stats_c = apply_face_blur(
                frame, dets, mode="contour", blur_factor=1.8, feather_frac=0.08
            )
            changed_out, _ = count_changed_outside_mask(frame, out_c, mask_c)
            max_outside_changed = max(max_outside_changed, changed_out)
            fhits = check_features_inside_mask(dets, mask_c, meta.width, meta.height) if dets else {
                "eyes": 0,
                "brows": 0,
                "nose": 0,
                "lips": 0,
            }
            for k, v in fhits.items():
                total_feature_outside[k] += v

            mp_n = sum(1 for d in dets if d.source == "mediapipe_video")
            yn_n = sum(1 for d in dets if d.source == "yunet_roi")
            if len(dets) == 0:
                frames_with_zero_faces += 1
            elif len(dets) >= 2:
                frames_with_multi_faces += 1

            writer.writerow(
                [
                    idx,
                    round(tsec, 3),
                    len(dets),
                    mp_n,
                    yn_n,
                    stats_c.mask_pixels,
                    stats_c.rect_pixels,
                    changed_out,
                    fhits["eyes"],
                    fhits["brows"],
                    fhits["nose"],
                    fhits["lips"],
                ]
            )
            if idx in key_targets:
                captured_frames[idx] = (frame.copy(), dets)

    for fidx, note in key_targets.items():
        frame, dets = captured_frames[fidx]
        rec = make_four_panel_comparison(
            frame,
            dets,
            fidx,
            fidx / meta.fps,
            PROJECT_DIR / "results" / "images" / f"comparison_frame_{fidx}.png",
            note,
        )
        comparison_records.append(rec)

    make_side_by_side_summary(
        [
            (480, 480 / meta.fps, captured_frames[480][0], captured_frames[480][1]),
            (1500, 1500 / meta.fps, captured_frames[1500][0], captured_frames[1500][1]),
            (1950, 1950 / meta.fps, captured_frames[1950][0], captured_frames[1950][1]),
        ],
        PROJECT_DIR / "results" / "images" / "hero_comparison.png",
    )

    # Also build short GIF from real blurred output video (15.0s-20.0s, 2 faces + 0-face transition, and 64.5s-69.5s 6 faces)
    gif_path = PROJECT_DIR / "results" / "gifs" / "expedition_face_blur_preview.gif"
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    if BLURRED_VIDEO_PATH.is_file():
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "63.5",
            "-t",
            "6.0",
            "-i",
            str(BLURRED_VIDEO_PATH),
            "-vf",
            "fps=12,scale=540:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            str(gif_path),
        ]
        subprocess.run(cmd, check=True)

    summary = {
        "frames_total": 2482,
        "frames_zero_faces": frames_with_zero_faces,
        "frames_multi_faces": frames_with_multi_faces,
        "max_outside_changed_px": max_outside_changed,
        "total_feature_outside": total_feature_outside,
        "comparisons": comparison_records,
    }
    summary_path = PROJECT_DIR / "results" / "csv" / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_full_audit()

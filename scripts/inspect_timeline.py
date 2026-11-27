#!/usr/bin/env python3
"""Inspect output video integrity and summarize missed/edge segments from audit CSV."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from faceblur.videoio import probe_video

IN_VID = PROJECT_DIR / "data" / "raw" / "expedition_44_45.webm"
OUT_VID = PROJECT_DIR / "results" / "videos" / "expedition_44_45_blurred.mp4"
AUDIT_CSV = PROJECT_DIR / "results" / "csv" / "expedition_44_45_audit.csv"


def main() -> int:
    in_meta = probe_video(IN_VID)
    out_meta = probe_video(OUT_VID)

    cap_in = cv2.VideoCapture(str(IN_VID))
    cap_out = cv2.VideoCapture(str(OUT_VID))
    if not cap_out.isOpened():
        raise RuntimeError(f"Could not reopen output video: {OUT_VID}")

    in_count = 0
    while cap_in.read()[0]:
        in_count += 1
    out_count = 0
    while cap_out.read()[0]:
        out_count += 1
    cap_in.release()
    cap_out.release()

    rows = []
    with AUDIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "idx": int(row["frame_idx"]),
                    "t": float(row["time_sec"]),
                    "faces": int(row["faces_total"]),
                    "mp": int(row["mediapipe_video_faces"]),
                    "yn": int(row["yunet_roi_faces"]),
                    "cpx": int(row["contour_pixels"]),
                    "rpx": int(row["rect_pixels"]),
                    "out_chg": int(row["outside_changed_px"]),
                }
            )

    # Identify contiguous runs of 0 faces vs >= 2 faces
    def contiguous_runs(pred) -> list[tuple[int, int, float, float, int]]:
        runs = []
        start = None
        for r in rows:
            if pred(r):
                if start is None:
                    start = r
            else:
                if start is not None:
                    prev = rows[r["idx"] - 1]
                    runs.append((start["idx"], prev["idx"], start["t"], prev["t"], prev["idx"] - start["idx"] + 1))
                    start = None
        if start is not None:
            prev = rows[-1]
            runs.append((start["idx"], prev["idx"], start["t"], prev["t"], prev["idx"] - start["idx"] + 1))
        return runs

    zero_runs = [x for x in contiguous_runs(lambda r: r["faces"] == 0) if x[4] >= 15]
    multi_runs = [x for x in contiguous_runs(lambda r: r["faces"] >= 2) if x[4] >= 10]
    max_faces_row = max(rows, key=lambda r: r["faces"])

    report = {
        "input_dims": [in_meta.width, in_meta.height],
        "output_dims": [out_meta.width, out_meta.height],
        "input_fps": round(in_meta.fps, 6),
        "output_fps": round(out_meta.fps, 6),
        "input_frames_read": in_count,
        "output_frames_read": out_count,
        "input_duration_sec": round(in_meta.duration_sec, 3),
        "output_duration_sec": round(out_meta.duration_sec, 3),
        "input_has_audio": in_meta.has_audio,
        "output_has_audio": out_meta.has_audio,
        "max_outside_changed_px": max(r["out_chg"] for r in rows),
        "max_faces_simultaneous": max_faces_row["faces"],
        "max_faces_first_frame": max_faces_row["idx"],
        "zero_face_runs_ge15f": zero_runs,
        "multi_face_runs_ge10f": multi_runs,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

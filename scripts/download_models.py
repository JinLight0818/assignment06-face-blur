#!/usr/bin/env python3
"""Download official MediaPipe FaceLandmarker and OpenCV YuNet model bundles."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

ASSETS = (
    (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url, expected_sha in ASSETS:
        target = MODELS_DIR / filename
        if target.is_file() and sha256_file(target) == expected_sha:
            print(f"[ok] {target} already exists (sha256={expected_sha[:12]}...)")
            continue
        print(f"[download] {url} -> {target}")
        req = urllib.request.Request(url, headers={"User-Agent": "TDBAssignment6/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, target.open("wb") as out:
            out.write(resp.read())
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            print(f"[warn] SHA-256 mismatch for {target}: got {actual_sha}, expected {expected_sha}")
        else:
            print(f"[ok] {target} verified ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

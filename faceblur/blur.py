"""Gaussian face blurring confined strictly inside face contour masks."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import EYE_INDICES, EYEBROW_INDICES, LIP_INDICES, NOSE_INDICES, FaceDetection


@dataclass
class FrameBlurStats:
    """Per-frame blur statistics for auditing mask area and pixel counts."""

    faces_detected: int = 0
    mask_pixels: int = 0
    rect_pixels: int = 0


def odd_kernel(value: float, minimum: int = 3) -> int:
    """Return an odd positive integer kernel size >= minimum."""
    k = max(int(minimum), int(round(value)))
    return k if k % 2 == 1 else k + 1


def apply_face_blur(
    frame_bgr: np.ndarray,
    detections: list[FaceDetection],
    mode: str = "contour",
    blur_factor: float = 1.8,
    feather_frac: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, FrameBlurStats]:
    """Blur every detected face using face-sized Gaussian blur.

    When mode='contour', blurred pixels are written strictly inside each face's
    contour polygon mask (with any edge feathering performed inside the mask).
    When mode='rect', the axis-aligned bounding rectangle of each face is
    blurred with the exact same Gaussian kernel for baseline comparison.
    """
    if mode not in {"contour", "rect"}:
        raise ValueError(f"Unsupported blur mode: {mode}")
    if blur_factor <= 0.0:
        raise ValueError(f"blur_factor must be > 0, got {blur_factor}")

    height, width = frame_bgr.shape[:2]
    if not detections:
        return frame_bgr, np.zeros((height, width), dtype=bool), FrameBlurStats()

    out = frame_bgr.copy()
    mask_union = np.zeros((height, width), dtype=bool)
    rect_union = np.zeros((height, width), dtype=bool)

    if mode == "rect":
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            rw, rh = x2 - x1, y2 - y1
            if rw < 2 or rh < 2:
                continue
            kw = odd_kernel(rw / blur_factor)
            kh = odd_kernel(rh / blur_factor)
            roi_src = frame_bgr[y1:y2, x1:x2]
            blurred = cv2.GaussianBlur(roi_src, (kw, kh), 0)
            out[y1:y2, x1:x2] = blurred
            mask_union[y1:y2, x1:x2] = True
            rect_union[y1:y2, x1:x2] = True
        return out, mask_union, FrameBlurStats(
            faces_detected=len(detections),
            mask_pixels=int(mask_union.sum()),
            rect_pixels=int(rect_union.sum()),
        )

    # Accumulate alpha and blurred colors so overlapping face ROIs never bleed
    # across masks or overwrite inner blurred centers with outer feathered borders.
    alpha_full = np.zeros((height, width), dtype=np.float32)
    blurred_full = np.zeros((height, width, 3), dtype=np.float32)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        rw, rh = x2 - x1, y2 - y1
        if rw < 2 or rh < 2:
            continue

        kw = odd_kernel(rw / blur_factor)
        kh = odd_kernel(rh / blur_factor)
        roi_src = frame_bgr[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi_src, (kw, kh), 0).astype(np.float32)

        local_poly = (det.contour - np.array([x1, y1], dtype=np.int32)).reshape(-1, 1, 2)
        mask_roi = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(mask_roi, [local_poly], 255)
        bool_roi = mask_roi > 0
        if not np.any(bool_roi):
            continue

        if feather_frac > 0.0:
            dist = cv2.distanceTransform(mask_roi, cv2.DIST_L2, 5)
            feather_px = max(2.0, min(12.0, feather_frac * min(rw, rh)))
            alpha_roi = np.clip(dist / feather_px, 0.0, 1.0)
        else:
            alpha_roi = bool_roi.astype(np.float32)

        sub_alpha = alpha_full[y1:y2, x1:x2]
        take = bool_roi & (alpha_roi >= sub_alpha)
        sub_alpha[take] = alpha_roi[take]
        blurred_full[y1:y2, x1:x2][take] = blurred[take]

        mask_union[y1:y2, x1:x2] |= bool_roi
        rect_union[y1:y2, x1:x2] = True

    if np.any(mask_union):
        a = alpha_full[mask_union][..., None]
        orig_px = frame_bgr[mask_union].astype(np.float32)
        blur_px = blurred_full[mask_union]
        out[mask_union] = np.clip(np.round(blur_px * a + orig_px * (1.0 - a)), 0, 255).astype(
            np.uint8
        )

    return out, mask_union, FrameBlurStats(
        faces_detected=len(detections),
        mask_pixels=int(mask_union.sum()),
        rect_pixels=int(rect_union.sum()),
    )


def count_changed_outside_mask(
    original_bgr: np.ndarray,
    processed_bgr: np.ndarray,
    mask_union: np.ndarray,
) -> tuple[int, int]:
    """Return (changed_pixels_outside_mask, total_pixels_outside_mask) before encoding."""
    diff = np.any(original_bgr != processed_bgr, axis=2)
    outside = ~mask_union
    return int((diff & outside).sum()), int(outside.sum())


def check_features_inside_mask(
    detections: list[FaceDetection],
    mask_union: np.ndarray,
    width: int,
    height: int,
) -> dict[str, int]:
    """Count landmarks from eyes, eyebrows, nose, and lips that fall outside mask_union."""
    outside_counts = {"eyes": 0, "brows": 0, "nose": 0, "lips": 0}
    groups = (
        ("eyes", EYE_INDICES),
        ("brows", EYEBROW_INDICES),
        ("nose", NOSE_INDICES),
        ("lips", LIP_INDICES),
    )
    for det in detections:
        if det.landmarks.shape[0] == 5:
            kp_groups = (
                ("eyes", (0, 1)),
                ("nose", (2,)),
                ("lips", (3, 4)),
            )
            for name, idxs in kp_groups:
                for idx in idxs:
                    px = int(np.clip(round(float(det.landmarks[idx, 0])), 0, width - 1))
                    py = int(np.clip(round(float(det.landmarks[idx, 1])), 0, height - 1))
                    if not mask_union[py, px]:
                        outside_counts[name] += 1
            continue

        for name, idxs in groups:
            for idx in idxs:
                px = int(np.clip(round(float(det.landmarks[idx, 0])), 0, width - 1))
                py = int(np.clip(round(float(det.landmarks[idx, 1])), 0, height - 1))
                if not mask_union[py, px]:
                    outside_counts[name] += 1
    return outside_counts

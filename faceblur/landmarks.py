"""Face landmark detection, alignment verification, and outer contour construction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

DEFAULT_NUM_FACES = 10


def _unique_indices(connections: Iterable[FaceLandmarksConnections.Connection]) -> list[int]:
    indices: set[int] = set()
    for conn in connections:
        indices.add(conn.start)
        indices.add(conn.end)
    return sorted(indices)


FACE_OVAL_INDICES: list[int] = [c.start for c in FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL]
EYE_INDICES: list[int] = _unique_indices(
    FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE + FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE
)
EYEBROW_INDICES: list[int] = _unique_indices(
    FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW
    + FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW
)
NOSE_INDICES: list[int] = _unique_indices(FaceLandmarksConnections.FACE_LANDMARKS_NOSE)
LIP_INDICES: list[int] = _unique_indices(FaceLandmarksConnections.FACE_LANDMARKS_LIPS)
CONTOUR_SUPPORT_INDICES: list[int] = sorted(
    set(FACE_OVAL_INDICES + EYE_INDICES + EYEBROW_INDICES + NOSE_INDICES + LIP_INDICES)
)


@dataclass
class FaceDetection:
    """Detected face landmarks, clipped outer contour, and bounding box."""

    landmarks: np.ndarray  # shape (N, 2), float32 in full-frame pixel coordinates
    oval_contour: np.ndarray  # shape (M, 2), int32 ordered FACE_OVAL clipped to frame
    contour: np.ndarray  # shape (K, 2), int32 convex hull clipped to frame
    bbox: tuple[int, int, int, int]  # inclusive-exclusive (x1, y1, x2, y2) clamped to frame
    source: str


def _clip_polygon_to_rect(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip a 2D polygon to [0, width - 1] x [0, height - 1] using Sutherland-Hodgman."""
    if len(poly) < 3 or width < 2 or height < 2:
        return np.empty((0, 2), dtype=np.float32)

    max_x = float(width - 1)
    max_y = float(height - 1)
    edges = (
        (lambda p: p[0] >= 0.0, lambda a, b: _intersect_x(a, b, 0.0)),
        (lambda p: p[0] <= max_x, lambda a, b: _intersect_x(a, b, max_x)),
        (lambda p: p[1] >= 0.0, lambda a, b: _intersect_y(a, b, 0.0)),
        (lambda p: p[1] <= max_y, lambda a, b: _intersect_y(a, b, max_y)),
    )

    output = [pt.astype(np.float32) for pt in poly]
    for inside, intersect in edges:
        if not output:
            return np.empty((0, 2), dtype=np.float32)
        input_pts = output
        output = []
        prev = input_pts[-1]
        for curr in input_pts:
            if inside(curr):
                if not inside(prev):
                    output.append(intersect(prev, curr))
                output.append(curr)
            elif inside(prev):
                output.append(intersect(prev, curr))
            prev = curr

    if len(output) < 3:
        return np.empty((0, 2), dtype=np.float32)
    arr = np.vstack(output).astype(np.float32)
    arr[:, 0] = np.clip(arr[:, 0], 0.0, max_x)
    arr[:, 1] = np.clip(arr[:, 1], 0.0, max_y)
    return arr


def _intersect_x(a: np.ndarray, b: np.ndarray, x_bound: float) -> np.ndarray:
    dx = b[0] - a[0]
    if abs(dx) < 1e-6:
        return np.array([x_bound, a[1]], dtype=np.float32)
    t = (x_bound - a[0]) / dx
    return np.array([x_bound, a[1] + t * (b[1] - a[1])], dtype=np.float32)


def _intersect_y(a: np.ndarray, b: np.ndarray, y_bound: float) -> np.ndarray:
    dy = b[1] - a[1]
    if abs(dy) < 1e-6:
        return np.array([a[0], y_bound], dtype=np.float32)
    t = (y_bound - a[1]) / dy
    return np.array([a[0] + t * (b[0] - a[0]), y_bound], dtype=np.float32)


def build_face_detection(
    landmarks_px: np.ndarray,
    width: int,
    height: int,
    source: str,
    margin_px: float = 1.5,
) -> FaceDetection | None:
    """Construct ordered face contour and safe clipped convex hull enclosing inner features."""
    raw_oval = landmarks_px[FACE_OVAL_INDICES]
    clipped_oval = _clip_polygon_to_rect(raw_oval, width, height)

    support_pts = landmarks_px[CONTOUR_SUPPORT_INDICES]
    hull = cv2.convexHull(support_pts.astype(np.float32)).reshape(-1, 2)
    if margin_px > 0.0 and len(hull) >= 3:
        center = hull.mean(axis=0)
        vecs = hull - center
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        hull = hull + np.where(norms > 1e-4, vecs / np.maximum(norms, 1e-4) * margin_px, 0.0)

    clipped_hull = _clip_polygon_to_rect(hull, width, height)
    if len(clipped_hull) < 3:
        return None

    hull_i = np.round(clipped_hull).astype(np.int32)
    oval_i = (
        np.round(clipped_oval).astype(np.int32)
        if len(clipped_oval) >= 3
        else hull_i
    )

    x1 = max(0, int(hull_i[:, 0].min()))
    y1 = max(0, int(hull_i[:, 1].min()))
    x2 = min(width, int(hull_i[:, 0].max()) + 1)
    y2 = min(height, int(hull_i[:, 1].max()) + 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return FaceDetection(
        landmarks=landmarks_px.astype(np.float32),
        oval_contour=oval_i,
        contour=hull_i,
        bbox=(x1, y1, x2, y2),
        source=source,
    )


def build_yunet_fallback_detection(
    face_row: np.ndarray,
    width: int,
    height: int,
    source: str = "yunet_fallback",
) -> FaceDetection | None:
    """Build an anatomical tapered face contour from YuNet's bbox and 5 facial keypoints.

    Used when MediaPipe FaceLandmarker returns no landmarks (e.g. steep profile or
    downward head tilt) or returns a misaligned mesh that misses YuNet's keypoints.
    """
    bx, by, bw, bh = [float(v) for v in face_row[:4]]
    if bw < 8.0 or bh < 8.0:
        return None

    re = face_row[4:6].astype(np.float32)
    le = face_row[6:8].astype(np.float32)
    nose = face_row[8:10].astype(np.float32)
    rm = face_row[10:12].astype(np.float32)
    lm = face_row[12:14].astype(np.float32)
    kps = np.vstack([re, le, nose, rm, lm]).astype(np.float32)

    eye_mid = 0.5 * (re + le)
    mouth_mid = 0.5 * (rm + lm)
    v_down = mouth_mid - eye_mid
    d_em = float(np.linalg.norm(v_down))
    if d_em < 4.0:
        u_down = np.array([0.0, 1.0], dtype=np.float32)
        d_em = max(8.0, 0.36 * bh)
    else:
        u_down = v_down / d_em
    u_right = np.array([-u_down[1], u_down[0]], dtype=np.float32)

    top_pt = eye_mid - 0.72 * d_em * u_down
    bot_pt = mouth_mid + 0.65 * d_em * u_down
    oval_center = 0.5 * (top_pt + bot_pt)
    box_center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
    lat_shift = float(np.dot(box_center - oval_center, u_right))
    oval_center = oval_center + 0.55 * lat_shift * u_right

    ry = 0.5 * float(np.linalg.norm(bot_pt - top_pt))
    rx = max(0.38 * bw, 0.62 * d_em)

    oval_angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    pts: list[np.ndarray] = []
    for ang in oval_angles:
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        taper = 1.0 - 0.20 * max(0.0, sa)
        pts.append(oval_center + (rx * taper * ca) * u_right + (ry * sa) * u_down)

    # Surround each YuNet keypoint with an 8-point rounded pad so eyes, eyebrows,
    # protruding profile noses, and speaking lips stay inside the full-blur core.
    pad_angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)

    def add_rounded_pad(center_pt: np.ndarray, r_lat: float, r_vert: float) -> None:
        for ang in pad_angles:
            pts.append(
                center_pt
                + (r_lat * float(np.cos(ang))) * u_right
                + (r_vert * float(np.sin(ang))) * u_down
            )

    add_rounded_pad(re - 0.10 * d_em * u_down, 0.22 * d_em, 0.28 * d_em)
    add_rounded_pad(le - 0.10 * d_em * u_down, 0.22 * d_em, 0.28 * d_em)
    add_rounded_pad(nose, 0.25 * d_em, 0.18 * d_em)
    add_rounded_pad(rm, 0.24 * d_em, 0.22 * d_em)
    add_rounded_pad(lm, 0.24 * d_em, 0.22 * d_em)

    hull = cv2.convexHull(np.array(pts, dtype=np.float32)).reshape(-1, 2)
    clipped = _clip_polygon_to_rect(hull, width, height)
    if len(clipped) < 3:
        return None

    poly_i = np.round(clipped).astype(np.int32)
    x1 = max(0, int(poly_i[:, 0].min()))
    y1 = max(0, int(poly_i[:, 1].min()))
    x2 = min(width, int(poly_i[:, 0].max()) + 1)
    y2 = min(height, int(poly_i[:, 1].max()) + 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return FaceDetection(
        landmarks=kps,
        oval_contour=poly_i,
        contour=poly_i,
        bbox=(x1, y1, x2, y2),
        source=source,
    )


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _containment_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """Fraction of `inner` box area contained inside `outer` box."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_inner = max(1e-6, max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1]))
    return inter / area_inner


def _box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _contour_covers_yunet_kps(
    contour: np.ndarray,
    det_box: tuple[float, float, float, float],
    yunet_box: tuple[float, float, float, float],
    kps: np.ndarray,
    min_kps: int = 5,
    min_dist_px: float = -1.5,
) -> bool:
    """Verify a MediaPipe face contour aligns with YuNet's box and 5 facial keypoints."""
    if _bbox_iou(det_box, yunet_box) < 0.25:
        return False
    poly_f = contour.astype(np.float32)
    hits = sum(
        1
        for px, py in kps
        if cv2.pointPolygonTest(poly_f, (float(px), float(py)), True) >= min_dist_px
    )
    return hits >= min_kps


class FaceLandmarkDetector:
    """Multi-face landmark detector using MediaPipe FaceLandmarker (+ YuNet ROI & fallback)."""

    def __init__(
        self,
        model_path: Path,
        detector_mode: str = "hybrid",
        yunet_path: Path | None = None,
        num_faces: int = DEFAULT_NUM_FACES,
        min_confidence: float = 0.45,
        roi_confidence: float = 0.35,
        yunet_threshold: float = 0.55,
        yunet_fallback_threshold: float = 0.70,
        running_mode: str = "video",
    ) -> None:
        if num_faces < 1:
            raise ValueError(f"num_faces must be >= 1, got {num_faces}")
        if detector_mode not in {"hybrid", "mediapipe"}:
            raise ValueError(f"Unsupported detector_mode: {detector_mode}")
        if running_mode not in {"video", "image"}:
            raise ValueError(f"Unsupported running_mode: {running_mode}")

        self.model_path = Path(model_path)
        self.detector_mode = detector_mode
        self.yunet_path = Path(yunet_path) if yunet_path is not None else None
        self.num_faces = int(num_faces)
        self.min_confidence = float(min_confidence)
        self.roi_confidence = float(roi_confidence)
        self.yunet_threshold = float(yunet_threshold)
        self.yunet_fallback_threshold = float(yunet_fallback_threshold)
        self.running_mode = running_mode

        self._prev_ts_ms = -1
        self._lm_main = None
        self._lm_roi = None
        self._yunet = None
        self._yunet_size: tuple[int, int] | None = None

    def __enter__(self) -> FaceLandmarkDetector:
        mode = RunningMode.VIDEO if self.running_mode == "video" else RunningMode.IMAGE
        main_opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            num_faces=self.num_faces,
            min_face_detection_confidence=self.min_confidence,
            min_face_presence_confidence=self.min_confidence,
            min_tracking_confidence=self.min_confidence,
        )
        self._lm_main = FaceLandmarker.create_from_options(main_opts)

        if self.detector_mode == "hybrid":
            if self.yunet_path is None or not self.yunet_path.is_file():
                raise FileNotFoundError(f"YuNet model not found: {self.yunet_path}")
            roi_opts = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=self.roi_confidence,
                min_face_presence_confidence=self.roi_confidence,
            )
            self._lm_roi = FaceLandmarker.create_from_options(roi_opts)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._lm_main is not None:
            self._lm_main.close()
            self._lm_main = None
        if self._lm_roi is not None:
            self._lm_roi.close()
            self._lm_roi = None

    def _ensure_yunet(self, width: int, height: int) -> cv2.FaceDetectorYN:
        assert self.yunet_path is not None
        if self._yunet is None:
            self._yunet = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (width, height),
                score_threshold=self.yunet_threshold,
                nms_threshold=0.3,
            )
            self._yunet_size = (width, height)
        elif self._yunet_size != (width, height):
            self._yunet.setInputSize((width, height))
            self._yunet_size = (width, height)
        return self._yunet

    def detect_frame(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[FaceDetection]:
        """Detect face landmarks and contours on a single BGR frame."""
        if self._lm_main is None:
            raise RuntimeError("FaceLandmarkDetector must be used inside a context manager.")

        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.running_mode == "video":
            ts = 0 if timestamp_ms is None else int(timestamp_ms)
            if ts <= self._prev_ts_ms:
                ts = self._prev_ts_ms + 1
            self._prev_ts_ms = ts
            result = self._lm_main.detect_for_video(mp_img, ts)
        else:
            result = self._lm_main.detect(mp_img)

        detections: list[FaceDetection] = []
        boxes: list[tuple[float, float, float, float]] = []

        for lms in result.face_landmarks or []:
            pts = np.array([[p.x * width, p.y * height] for p in lms], dtype=np.float32)
            det = build_face_detection(pts, width, height, source="mediapipe_video")
            if det is not None:
                detections.append(det)
                boxes.append(tuple(float(v) for v in det.bbox))

        if self.detector_mode == "hybrid" and self._lm_roi is not None:
            self._detect_yunet_rois(frame_bgr, rgb, width, height, detections, boxes)

        return detections

    def _detect_yunet_rois(
        self,
        frame_bgr: np.ndarray,
        rgb: np.ndarray,
        width: int,
        height: int,
        detections: list[FaceDetection],
        boxes: list[tuple[float, float, float, float]],
    ) -> None:
        assert self._lm_roi is not None
        yunet = self._ensure_yunet(width, height)
        _, raw_faces = yunet.detect(frame_bgr)
        if raw_faces is None:
            return

        for face_row in raw_faces:
            bx, by, bw, bh = [float(v) for v in face_row[:4]]
            score = float(face_row[14])
            kps = face_row[4:14].reshape(5, 2).astype(np.float32)
            ybox = (bx, by, bx + bw, by + bh)
            cx, cy = bx + bw * 0.5, by + bh * 0.5

            # Skip nested sub-detections inside an already-covered larger face (e.g. eye inside goggles).
            if any(
                _containment_ratio(ybox, eb) > 0.70 and _box_area(eb) > 1.8 * _box_area(ybox)
                for eb in boxes
            ):
                continue

            # Check existing detections: accept only if aligned with YuNet's box and keypoints.
            matched_idx = None
            for idx_det, det in enumerate(detections):
                eb = boxes[idx_det]
                if _bbox_iou(ybox, eb) > 0.25 or (eb[0] <= cx <= eb[2] and eb[1] <= cy <= eb[3]):
                    matched_idx = idx_det
                    break

            if matched_idx is not None:
                if _contour_covers_yunet_kps(detections[matched_idx].contour, boxes[matched_idx], ybox, kps):
                    continue
                # Existing MediaPipe mesh missed YuNet's eyes/nose/mouth; replace via ROI/fallback.
                del detections[matched_idx]
                del boxes[matched_idx]

            side = max(bw, bh) * 2.4
            x1 = max(0, int(cx - side * 0.5))
            y1 = max(0, int(cy - side * 0.5))
            x2 = min(width, int(cx + side * 0.5))
            y2 = min(height, int(cy + side * 0.5))

            det: FaceDetection | None = None
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                crop = rgb[y1:y2, x1:x2]
                ch, cw = crop.shape[:2]
                if min(ch, cw) < 192:
                    scale = max(192.0 / min(ch, cw), 2.0)
                    crop = cv2.resize(
                        crop,
                        (int(round(cw * scale)), int(round(ch * scale))),
                        interpolation=cv2.INTER_LINEAR,
                    )

                roi_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
                roi_res = self._lm_roi.detect(roi_img)
                if roi_res.face_landmarks:
                    best = min(
                        roi_res.face_landmarks,
                        key=lambda lm: (np.mean([p.x for p in lm]) - 0.5) ** 2
                        + (np.mean([p.y for p in lm]) - 0.5) ** 2,
                    )
                    pts = np.array(
                        [[x1 + p.x * (x2 - x1), y1 + p.y * (y2 - y1)] for p in best],
                        dtype=np.float32,
                    )
                    cand = build_face_detection(pts, width, height, source="yunet_roi")
                    if cand is not None and _contour_covers_yunet_kps(
                        cand.contour, tuple(float(v) for v in cand.bbox), ybox, kps
                    ):
                        det = cand

            if det is None and self.yunet_fallback_threshold > 0.0 and score >= self.yunet_fallback_threshold:
                det = build_yunet_fallback_detection(face_row, width, height, source="yunet_fallback")

            if det is None:
                continue
            dbox = tuple(float(v) for v in det.bbox)
            if any(
                _bbox_iou(dbox, eb) > 0.35
                or (_containment_ratio(dbox, eb) > 0.70 and _box_area(eb) > 1.8 * _box_area(dbox))
                for eb in boxes
            ):
                continue
            detections.append(det)
            boxes.append(dbox)

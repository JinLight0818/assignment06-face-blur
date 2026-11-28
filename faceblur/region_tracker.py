"""Planar 4-corner polygon region tracking with occlusion detection and re-acquisition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import cv2
import numpy as np

from .landmarks import FaceDetection, _clip_polygon_to_rect


def parse_quad_spec(text: str) -> np.ndarray:
    """Parse 'x1,y1,x2,y2,x3,y3,x4,y4' into shape (4, 2) float32 array."""
    parts = [float(p.strip()) for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 8:
        raise ValueError(f"Expected 8 numbers (x1,y1..x4,y4) for 4-corner quad, got {len(parts)}: '{text}'")
    return np.array(parts, dtype=np.float32).reshape(4, 2)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as top-left, top-right, bottom-right, bottom-left."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(-1)
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(diff))]
    bl = arr[int(np.argmax(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _polygon_area(quad: np.ndarray) -> float:
    return float(abs(cv2.contourArea(quad.astype(np.float32))))


def _is_valid_convex_quad(quad: np.ndarray, min_area: float = 64.0) -> bool:
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return False
    area = _polygon_area(quad)
    if area < min_area:
        return False
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return False
    # Reject collapsed/extreme skewed quads via interior corner angles
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 4.0 or n2 < 4.0:
            return False
        cos_ang = float(np.dot(v1, v2) / (n1 * n2))
        if cos_ang > 0.94 or cos_ang < -0.98:  # < ~19 deg or > ~168 deg
            return False
    return True


def _expand_quad(quad: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0.0:
        return quad.copy()
    center = quad.mean(axis=0, keepdims=True)
    return (center + (1.0 + factor) * (quad - center)).astype(np.float32)


def _warp_canonical_gray(
    gray: np.ndarray,
    quad: np.ndarray,
    size: tuple[int, int] = (128, 80),
) -> np.ndarray:
    dst = np.array(
        [[0.0, 0.0], [size[0] - 1.0, 0.0], [size[0] - 1.0, size[1] - 1.0], [0.0, size[1] - 1.0]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(gray, mat, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _ncc_score(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    a = patch_a.astype(np.float32).ravel()
    b = patch_b.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def _quad_to_detection(quad: np.ndarray, width: int, height: int, source: str) -> FaceDetection | None:
    clipped = _clip_polygon_to_rect(quad.astype(np.float32), width, height)
    if len(clipped) < 3:
        return None
    poly_i = np.round(clipped).astype(np.int32)
    x1 = max(0, int(poly_i[:, 0].min()))
    y1 = max(0, int(poly_i[:, 1].min()))
    x2 = min(width, int(poly_i[:, 0].max()) + 1)
    y2 = min(height, int(poly_i[:, 1].max()) + 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    if cv2.contourArea(poly_i) < 16.0:
        return None
    return FaceDetection(
        landmarks=quad.astype(np.float32),
        oval_contour=poly_i,
        contour=poly_i,
        bbox=(x1, y1, x2, y2),
        source=source,
    )


def select_quad_interactive(frame_bgr: np.ndarray, window_title: str) -> np.ndarray | None:
    """Allow interactive selection of 4 corners on a single frame via OpenCV window."""
    pts: list[tuple[float, float]] = []
    canvas = frame_bgr.copy()

    def redraw() -> np.ndarray:
        vis = canvas.copy()
        h, w = vis.shape[:2]
        msg = f"Click 4 corners clockwise ({len(pts)}/4). r=reset, Enter/Space=confirm, Esc=skip"
        cv2.rectangle(vis, (8, 8), (min(w - 8, 760), 36), (20, 20, 20), -1)
        cv2.putText(vis, msg, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            cv2.circle(vis, (int(round(px)), int(round(py))), 5, (0, 255, 0), -1)
            cv2.putText(vis, str(idx + 1), (int(round(px)) + 7, int(round(py)) - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        if len(pts) >= 2:
            poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [poly], len(pts) == 4, (0, 220, 255), 2)
        return vis

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((float(x), float(y)))

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, on_mouse)
    try:
        while True:
            cv2.imshow(window_title, redraw())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("r"), ord("R")):
                pts.clear()
            elif key in (13, 10, 32) and len(pts) == 4:
                return np.array(pts, dtype=np.float32)
            elif key == 27 or cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyWindow(window_title)


@dataclass
class RegionTrackStep:
    """Per-frame region tracking result."""

    frame_idx: int
    visible: bool
    quad: np.ndarray | None
    detection: FaceDetection | None
    method: str
    ncc: float
    inliers: int
    visible_area_frac: float
    reselected: bool = False


class PlanarRegionTracker:
    """Tracks a 4-corner planar region with SIFT RANSAC + forward-backward LK flow.

    Also performs template appearance verification (normalized cross-correlation)
    so total occlusion or exit suppresses the mask cleanly rather than leaving a
    phantom blur box at the old position, and re-acquires when the object returns.
    """

    def __init__(
        self,
        initial_frame_bgr: np.ndarray,
        initial_quad: np.ndarray,
        track_expand: float = 0.35,
        ncc_threshold: float = 0.42,
        min_visible_frac: float = 0.25,
        min_sift_inliers: int = 8,
        reselect_fn: Callable[[np.ndarray, int], np.ndarray | None] | None = None,
    ) -> None:
        self.track_expand = float(track_expand)
        self.ncc_threshold = float(ncc_threshold)
        self.min_visible_frac = float(min_visible_frac)
        self.min_sift_inliers = int(min_sift_inliers)
        self.reselect_fn = reselect_fn

        self._sift = cv2.SIFT_create(nfeatures=900)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        self.lost_frames = 0
        self.reselect_events: list[int] = []
        self._init_reference(initial_frame_bgr, initial_quad)

    def _init_reference(self, frame_bgr: np.ndarray, quad: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        ordered = quad.astype(np.float32).reshape(4, 2)
        if not _is_valid_convex_quad(ordered, min_area=25.0):
            raise ValueError(f"Initial quad is invalid or degenerate: {ordered.tolist()}")

        self.ref_quad = ordered
        self.ref_area = _polygon_area(ordered)
        self.ref_support_quad = _expand_quad(ordered, self.track_expand)
        self.ref_patch = _warp_canonical_gray(gray, ordered)
        self.ref_support_patch = _warp_canonical_gray(gray, self.ref_support_quad)

        # Build feature extraction mask clipped to image for reference SIFT keypoints
        sup_clip = _clip_polygon_to_rect(self.ref_support_quad, w, h)
        ref_mask = np.zeros((h, w), dtype=np.uint8)
        if len(sup_clip) >= 3:
            cv2.fillPoly(ref_mask, [np.round(sup_clip).astype(np.int32)], 255)
        kps, desc = self._sift.detectAndCompute(gray, ref_mask)
        self.ref_kps = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.empty((0, 2), np.float32)
        self.ref_desc = desc

        self.curr_quad: np.ndarray | None = ordered.copy()
        self.prev_good_gray = gray.copy()
        self.prev_good_quad = ordered.copy()
        self.prev_good_pts = self._detect_lk_points(gray, self.ref_support_quad)
        self.lost_frames = 0

    def _detect_lk_points(self, gray: np.ndarray, support_quad: np.ndarray) -> np.ndarray:
        h, w = gray.shape[:2]
        clip = _clip_polygon_to_rect(support_quad, w, h)
        if len(clip) < 3:
            return np.empty((0, 1, 2), dtype=np.float32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(clip).astype(np.int32)], 255)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=4, mask=mask)
        if pts is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return pts.astype(np.float32)

    def _validate_candidate(
        self,
        gray: np.ndarray,
        cand_quad: np.ndarray,
        min_inliers_or_pts: int,
        support_count: int,
    ) -> tuple[bool, float, float]:
        if not _is_valid_convex_quad(cand_quad, min_area=max(25.0, 0.12 * self.ref_area)):
            return False, 0.0, 0.0
        area = _polygon_area(cand_quad)
        if area > 6.0 * self.ref_area or area < 0.14 * self.ref_area:
            return False, 0.0, 0.0

        h, w = gray.shape[:2]
        clipped = _clip_polygon_to_rect(cand_quad, w, h)
        if len(clipped) < 3:
            return False, 0.0, 0.0
        vis_frac = float(abs(cv2.contourArea(clipped.astype(np.float32))) / max(area, 1e-6))
        if vis_frac < self.min_visible_frac:
            return False, 0.0, vis_frac

        if support_count < min_inliers_or_pts:
            return False, 0.0, vis_frac

        patch = _warp_canonical_gray(gray, cand_quad)
        ncc_core = _ncc_score(self.ref_patch, patch)
        sup_patch = _warp_canonical_gray(gray, _expand_quad(cand_quad, self.track_expand))
        ncc_sup = _ncc_score(self.ref_support_patch, sup_patch)
        ncc = max(ncc_core, 0.7 * ncc_core + 0.3 * ncc_sup)
        if ncc < self.ncc_threshold:
            return False, ncc, vis_frac
        return True, ncc, vis_frac

    def _try_sift_homography(self, gray: np.ndarray, search_quad: np.ndarray | None) -> tuple[np.ndarray | None, int, float, float]:
        if self.ref_desc is None or len(self.ref_kps) < self.min_sift_inliers:
            return None, 0, 0.0, 0.0

        h, w = gray.shape[:2]
        roi_mask = None
        if search_quad is not None:
            big = _expand_quad(search_quad, max(1.0, self.track_expand + 0.8))
            clip = _clip_polygon_to_rect(big, w, h)
            if len(clip) >= 3:
                roi_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(roi_mask, [np.round(clip).astype(np.int32)], 255)

        kps_cur, desc_cur = self._sift.detectAndCompute(gray, roi_mask)
        if desc_cur is None or len(kps_cur) < self.min_sift_inliers:
            if roi_mask is not None:
                kps_cur, desc_cur = self._sift.detectAndCompute(gray, None)
            if desc_cur is None or len(kps_cur) < self.min_sift_inliers:
                return None, 0, 0.0, 0.0

        matches = self._matcher.knnMatch(self.ref_desc, desc_cur, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good.append(pair[0])
        if len(good) < self.min_sift_inliers:
            return None, len(good), 0.0, 0.0

        src_pts = np.array([self.ref_kps[m.queryIdx] for m in good], dtype=np.float32).reshape(-1, 1, 2)
        dst_pts = np.array([kps_cur[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
        H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
        if H is None or inlier_mask is None:
            return None, 0, 0.0, 0.0

        inliers = int(inlier_mask.sum())
        cand_quad = cv2.perspectiveTransform(self.ref_quad.reshape(1, 4, 2), H).reshape(4, 2)
        ok, ncc, vis_frac = self._validate_candidate(gray, cand_quad, self.min_sift_inliers, inliers)
        if not ok:
            return None, inliers, ncc, vis_frac
        return cand_quad.astype(np.float32), inliers, ncc, vis_frac

    def _try_lk_flow(self, gray: np.ndarray) -> tuple[np.ndarray | None, int, float, float]:
        if len(self.prev_good_pts) < 6:
            return None, 0, 0.0, 0.0

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_good_gray, gray, self.prev_good_pts, None, **self._lk_params)
        if p1 is None or st1 is None:
            return None, 0, 0.0, 0.0
        p0_rec, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_good_gray, p1, None, **self._lk_params)
        if p0_rec is None or st2 is None:
            return None, 0, 0.0, 0.0

        fb_err = np.linalg.norm((self.prev_good_pts - p0_rec).reshape(-1, 2), axis=1)
        valid = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.2)
        n_valid = int(valid.sum())
        if n_valid < 5:
            return None, n_valid, 0.0, 0.0

        src = self.prev_good_pts[valid]
        dst = p1[valid]

        cand_quad: np.ndarray | None = None
        inliers = 0
        if n_valid >= 6:
            H, mask_h = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
            if H is not None and mask_h is not None and int(mask_h.sum()) >= 5:
                cand_quad = cv2.perspectiveTransform(self.prev_good_quad.reshape(1, 4, 2), H).reshape(4, 2)
                inliers = int(mask_h.sum())

        if cand_quad is None:
            M, mask_a = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if M is not None and mask_a is not None and int(mask_a.sum()) >= 4:
                cand_quad = cv2.transform(self.prev_good_quad.reshape(1, 4, 2), M).reshape(4, 2)
                inliers = int(mask_a.sum())

        if cand_quad is None:
            return None, n_valid, 0.0, 0.0

        ok, ncc, vis_frac = self._validate_candidate(gray, cand_quad, 4, inliers)
        if not ok:
            return None, inliers, ncc, vis_frac
        return cand_quad.astype(np.float32), inliers, ncc, vis_frac

    def reanchor(self, frame_bgr: np.ndarray, quad: np.ndarray, frame_idx: int) -> RegionTrackStep:
        """Reset reference tracking state cleanly from a manually selected/keyframed quad."""
        self._init_reference(frame_bgr, quad)
        self.reselect_events.append(frame_idx)
        h, w = frame_bgr.shape[:2]
        det = _quad_to_detection(self.ref_quad, w, h, source="manual_reanchor")
        return RegionTrackStep(
            frame_idx=frame_idx,
            visible=det is not None,
            quad=self.ref_quad.copy(),
            detection=det,
            method="manual_reanchor",
            ncc=1.0,
            inliers=len(self.ref_kps),
            visible_area_frac=1.0,
            reselected=True,
        )

    def update(self, frame_bgr: np.ndarray, frame_idx: int) -> RegionTrackStep:
        """Update tracked 4-corner quad on frame `frame_idx`, suppressing mask if lost/occluded."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if frame_idx == 0 and self.curr_quad is not None:
            det0 = _quad_to_detection(self.curr_quad, w, h, source="region_init")
            return RegionTrackStep(
                frame_idx=0,
                visible=det0 is not None,
                quad=self.curr_quad.copy(),
                detection=det0,
                method="init",
                ncc=1.0,
                inliers=len(self.ref_kps),
                visible_area_frac=1.0,
            )

        # Stage 1: Drift-free SIFT RANSAC directly against reference keyframe
        cand, inliers, ncc, vis_frac = self._try_sift_homography(
            gray, None if self.curr_quad is None else self.curr_quad
        )
        method = "sift_homography"

        # Stage 2: Forward-backward LK fallback when target is visible and SIFT is sparse
        if cand is None and self.curr_quad is not None:
            cand, inliers, ncc, vis_frac = self._try_lk_flow(gray)
            method = "lk_optical_flow"

        if cand is not None:
            det = _quad_to_detection(cand, w, h, source=method)
            if det is not None:
                self.curr_quad = cand
                self.prev_good_gray = gray.copy()
                self.prev_good_quad = cand.copy()
                pts = self._detect_lk_points(gray, _expand_quad(cand, self.track_expand))
                if len(pts) >= 4:
                    self.prev_good_pts = pts
                self.lost_frames = 0
                return RegionTrackStep(
                    frame_idx=frame_idx,
                    visible=True,
                    quad=cand,
                    detection=det,
                    method=method,
                    ncc=round(ncc, 3),
                    inliers=inliers,
                    visible_area_frac=round(vis_frac, 3),
                )

        # Lost (occluded or exited frame) — never keep a phantom blur at old coordinates.
        self.curr_quad = None
        self.lost_frames += 1

        if self.reselect_fn is not None:
            new_quad = self.reselect_fn(frame_bgr, frame_idx)
            if new_quad is not None:
                return self.reanchor(frame_bgr, new_quad, frame_idx)

        return RegionTrackStep(
            frame_idx=frame_idx,
            visible=False,
            quad=None,
            detection=None,
            method="lost_occluded_or_exit",
            ncc=round(ncc, 3),
            inliers=inliers,
            visible_area_frac=round(vis_frac, 3),
        )

"""Unit and CLI tests for faceblur package and blur_faces.py."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from faceblur.blur import (
    apply_face_blur,
    check_features_inside_mask,
    count_changed_outside_mask,
)
from faceblur.landmarks import (
    CONTOUR_SUPPORT_INDICES,
    FaceDetection,
    _contour_covers_yunet_kps,
    build_face_detection,
    build_yunet_fallback_detection,
)
from faceblur.videoio import validate_io_paths

MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"
YUNET_PATH = PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"


def _make_synthetic_landmarks(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    """Create 478 synthetic landmarks arranged in an ellipse centered at (cx, cy)."""
    pts = np.zeros((478, 2), dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    pts[:, 0] = cx + rx * 0.45 * np.cos(angles)
    pts[:, 1] = cy + ry * 0.45 * np.sin(angles)

    # Place FACE_OVAL points along the outer perimeter
    from faceblur.landmarks import FACE_OVAL_INDICES

    oval_angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL_INDICES), endpoint=False)
    for k, idx in enumerate(FACE_OVAL_INDICES):
        pts[idx, 0] = cx + rx * np.cos(oval_angles[k])
        pts[idx, 1] = cy + ry * np.sin(oval_angles[k])
    return pts


class FaceBlurUnitTests(unittest.TestCase):
    def test_edge_clipping_and_feature_containment(self) -> None:
        w, h = 200, 150
        # Face extending outside left and top frame edges
        lms = _make_synthetic_landmarks(cx=10.0, cy=12.0, rx=45.0, ry=55.0)
        det = build_face_detection(lms, width=w, height=h, source="synthetic")
        self.assertIsNotNone(det)
        assert det is not None
        self.assertTrue((det.contour[:, 0] >= 0).all() and (det.contour[:, 0] < w).all())
        self.assertTrue((det.contour[:, 1] >= 0).all() and (det.contour[:, 1] < h).all())

        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        out, mask_c, stats_c = apply_face_blur(img, [det], mode="contour", blur_factor=2.0)
        changed_out, _ = count_changed_outside_mask(img, out, mask_c)
        self.assertEqual(changed_out, 0)
        hits = check_features_inside_mask([det], mask_c, w, h)
        self.assertEqual(sum(hits.values()), 0)

        out_r, mask_r, stats_r = apply_face_blur(img, [det], mode="rect", blur_factor=2.0)
        self.assertLess(stats_c.mask_pixels, stats_r.rect_pixels)
        changed_out_r, _ = count_changed_outside_mask(img, out_r, mask_r)
        self.assertEqual(changed_out_r, 0)

    def test_no_face_passthrough(self) -> None:
        img = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        out, mask, stats = apply_face_blur(img, [], mode="contour")
        self.assertEqual(stats.faces_detected, 0)
        self.assertEqual(int(mask.sum()), 0)
        self.assertTrue(np.array_equal(img, out))

    def test_overlapping_faces_keep_outside_unchanged(self) -> None:
        w, h = 240, 180
        img = np.random.randint(20, 230, (h, w, 3), dtype=np.uint8)
        d1 = build_face_detection(_make_synthetic_landmarks(90, 90, 40, 50), w, h, "s1")
        d2 = build_face_detection(_make_synthetic_landmarks(135, 95, 40, 50), w, h, "s2")
        assert d1 is not None and d2 is not None
        out, mask, stats = apply_face_blur(img, [d1, d2], mode="contour")
        self.assertEqual(stats.faces_detected, 2)
        changed_out, total_out = count_changed_outside_mask(img, out, mask)
        self.assertEqual(changed_out, 0)
        self.assertGreater(total_out, 0)
        self.assertGreater(CONTOUR_SUPPORT_INDICES[0], -1)

    def test_yunet_fallback_contour_covers_profile_keypoints(self) -> None:
        w, h = 1280, 720
        # Real profile keypoint layout matching frame #75 face E (left-facing profile)
        face_row = np.array(
            [1057.8, 304.6, 53.7, 96.7, 1068.5, 342.7, 1075.7, 344.6, 1060.6, 358.6, 1067.5, 375.9, 1072.1, 376.1, 0.842],
            dtype=np.float32,
        )
        det = build_yunet_fallback_detection(face_row, w, h)
        self.assertIsNotNone(det)
        assert det is not None
        img = np.random.randint(10, 240, (h, w, 3), dtype=np.uint8)
        out, mask_c, stats_c = apply_face_blur(img, [det], mode="contour", blur_factor=1.8)
        changed_out, _ = count_changed_outside_mask(img, out, mask_c)
        self.assertEqual(changed_out, 0)
        hits = check_features_inside_mask([det], mask_c, w, h)
        self.assertEqual(sum(hits.values()), 0)
        _, _, stats_r = apply_face_blur(img, [det], mode="rect", blur_factor=1.8)
        self.assertLess(stats_c.mask_pixels, stats_r.rect_pixels)

    def test_misaligned_mediapipe_contour_rejected_by_yunet_keypoints(self) -> None:
        # Shifted contour around (100..150, 100..180) must reject keypoints at (155..170)
        shifted_contour = np.array([[100, 100], [148, 100], [148, 180], [100, 180]], dtype=np.int32)
        kps = np.array([[156, 125], [164, 125], [168, 142], [157, 160], [163, 160]], dtype=np.float32)
        self.assertFalse(
            _contour_covers_yunet_kps(
                shifted_contour,
                (100.0, 100.0, 148.0, 180.0),
                (120.0, 100.0, 175.0, 180.0),
                kps,
            )
        )

    def test_cli_error_cases(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dummy_vid = tmp / "sample.mp4"
            vw = cv2.VideoWriter(str(dummy_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (128, 96))
            for _ in range(5):
                vw.write(np.zeros((96, 128, 3), dtype=np.uint8))
            vw.release()

            # 1. Missing input
            res1 = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "blur_faces.py"), "-i", str(tmp / "nope.mp4"), "-o", str(tmp / "o.mp4")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res1.returncode, 0)
            self.assertIn("nope.mp4", res1.stderr)

            # 2. Missing model
            res2 = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "blur_faces.py"),
                    "-i",
                    str(dummy_vid),
                    "-o",
                    str(tmp / "o.mp4"),
                    "--model",
                    str(tmp / "missing_model.task"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("missing_model.task", res2.stderr)

            # 3. Same input == output overwrite protection
            res3 = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "blur_faces.py"), "-i", str(dummy_vid), "-o", str(dummy_vid)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res3.returncode, 0)
            self.assertIn("overwrite", res3.stderr.lower())

            # 4. Unopenable output (output path is a directory)
            out_dir = tmp / "out_is_dir"
            out_dir.mkdir()
            res4 = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "blur_faces.py"), "-i", str(dummy_vid), "-o", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res4.returncode, 0)
            self.assertIn("out_is_dir", res4.stderr)

            # 5. Direct validate_io_paths check with parent as regular file
            bad_parent = tmp / "file_parent"
            bad_parent.write_text("x", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                validate_io_paths(dummy_vid, bad_parent / "out.mp4", MODEL_PATH, YUNET_PATH, use_hybrid=True)

    def test_live_blur_cli_guards_and_headless_stream(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cam_vid = tmp / "cam_feed.mp4"
            vw = cv2.VideoWriter(str(cam_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
            for idx in range(6):
                frame = np.full((120, 160, 3), 60 + idx * 5, dtype=np.uint8)
                vw.write(frame)
            vw.release()

            # 1. Existing output file without --overwrite must fail clearly
            existing_out = tmp / "already_here.mp4"
            existing_out.write_bytes(b"placeholder")
            r_exists = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "live_blur.py"), "-c", str(cam_vid), "-o", str(existing_out), "--no-display"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_exists.returncode, 0)
            self.assertIn("already exists", r_exists.stderr.lower())

            # 2. Missing model fails clearly
            r_model = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "live_blur.py"),
                    "-c",
                    str(cam_vid),
                    "-o",
                    str(tmp / "out.mp4"),
                    "--model",
                    str(tmp / "missing_lm.task"),
                    "--no-display",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_model.returncode, 0)
            self.assertIn("missing_lm.task", r_model.stderr)

            # 3. Unopenable camera fails clearly
            r_cam = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "live_blur.py"), "-c", "99", "-o", str(tmp / "out_cam.mp4"), "--no-display"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_cam.returncode, 0)
            self.assertIn("99", r_cam.stderr)

            # 4. Headless run using recorded feed + --verify-outside-mask + --overwrite
            if MODEL_PATH.is_file() and YUNET_PATH.is_file():
                out_ok = tmp / "live_ok.mp4"
                r_ok = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_DIR / "live_blur.py"),
                        "-c",
                        str(cam_vid),
                        "-o",
                        str(out_ok),
                        "--no-display",
                        "--fps",
                        "15",
                        "--max-frames",
                        "5",
                        "--mirror",
                        "--verify-outside-mask",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_ok.returncode, 0, msg=r_ok.stderr)
                self.assertTrue(out_ok.is_file() and out_ok.stat().st_size > 0)

    def test_live_blur_timestamp_pacing_matches_real_duration(self) -> None:
        if not (MODEL_PATH.is_file() and YUNET_PATH.is_file()):
            self.skipTest("Face models not downloaded")
        import time
        from types import SimpleNamespace
        from unittest import mock
        import live_blur

        # Simulate slow cold-start intervals (~8 fps) followed by ~15 fps intervals
        # for 10 unique frames; output MP4 duration must track real capture time, not 8 fps slow-mo.
        delays = [0.0, 0.13, 0.13, 0.13, 0.13, 0.06, 0.06, 0.06, 0.06, 0.06]
        blank = np.full((120, 160, 3), 180, dtype=np.uint8)
        real_videocapture = cv2.VideoCapture

        class _VariableRateCapture:
            def __init__(self, src):
                self._real = real_videocapture(src) if str(src).endswith(".mp4") else None
                self._idx = 0

            def isOpened(self) -> bool:
                return self._real.isOpened() if self._real is not None else True

            def get(self, prop_id: int) -> float:
                if self._real is not None:
                    return float(self._real.get(prop_id))
                return 30.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

            def read(self):
                if self._real is not None:
                    return self._real.read()
                if self._idx >= len(delays):
                    return False, None
                if delays[self._idx] > 0:
                    time.sleep(delays[self._idx])
                self._idx += 1
                return True, blank.copy()

            def release(self) -> None:
                if self._real is not None:
                    self._real.release()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_mp4 = tmp / "paced.mp4"
            stats_json = tmp / "paced_stats.json"
            args = SimpleNamespace(
                camera="0",
                output=str(out_mp4),
                mode="contour",
                detector="mediapipe",
                model=str(MODEL_PATH),
                yunet_model=str(YUNET_PATH),
                num_faces=2,
                blur_factor=1.8,
                feather_frac=0.08,
                min_confidence=0.45,
                yunet_fallback_threshold=0.70,
                fps=0.0,
                mirror=False,
                overwrite=False,
                writer="auto",
                verify_outside_mask=True,
                no_display=True,
                max_frames=0,
                max_seconds=0.0,
                save_stats=str(stats_json),
            )
            with mock.patch.object(live_blur.cv2, "VideoCapture", _VariableRateCapture):
                stats = live_blur.run_live_blur(args)

            self.assertEqual(stats["camera_reported_fps"], 30.0)
            self.assertEqual(stats["output_fps"], 30.0)
            self.assertEqual(stats["frames_processed"], len(delays))
            self.assertGreater(stats["frames_written"], len(delays))
            self.assertLess(abs(stats["output_duration_sec"] - stats["capture_elapsed_sec"]), 0.15)
            self.assertEqual(stats["max_outside_pixels_changed"], 0)
            self.assertTrue(stats_json.is_file())

    def test_planar_region_tracker_rotation_occlusion_and_reacquire(self) -> None:
        from faceblur.region_tracker import PlanarRegionTracker

        w, h = 360, 260
        # Build rich textured background and distinct textured card patch
        rng = np.random.default_rng(7)
        bg = np.full((h, w, 3), 210, dtype=np.uint8)
        card = np.full((120, 180, 3), 245, dtype=np.uint8)
        cv2.rectangle(card, (6, 6), (173, 113), (30, 60, 140), 3)
        cv2.putText(card, "ID: 8421-X", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        cv2.putText(card, "NAME: DEMO", (16, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 120), 2)
        for pt in rng.integers(10, 170, size=(20, 2)):
            cv2.circle(card, (int(pt[0]), min(110, int(pt[1]))), 2, (40, 40, 40), -1)

        src_corners = np.array([[0, 0], [179, 0], [179, 119], [0, 119]], dtype=np.float32)

        def render_card_frame(center_xy: tuple[float, float], angle_deg: float, occlude: bool = False) -> tuple[np.ndarray, np.ndarray]:
            M = cv2.getRotationMatrix2D((90.0, 60.0), angle_deg, 1.0)
            M[0, 2] += center_xy[0] - 90.0
            M[1, 2] += center_xy[1] - 60.0
            frame = bg.copy()
            warped_card = cv2.warpAffine(card, M, (w, h), borderValue=(0, 0, 0))
            mask = cv2.warpAffine(np.full((120, 180), 255, dtype=np.uint8), M, (w, h)) > 0
            frame[mask] = warped_card[mask]
            quad = cv2.transform(src_corners.reshape(1, 4, 2), M).reshape(4, 2).astype(np.float32)
            if occlude:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (110, 140, 180), -1)
            return frame, quad

        f0, q0 = render_card_frame((150.0, 120.0), 0.0)
        tracker = PlanarRegionTracker(f0, q0, track_expand=0.05)

        f1, q1 = render_card_frame((195.0, 130.0), 25.0)
        step1 = tracker.update(f1, 1)
        self.assertTrue(step1.visible)
        self.assertIsNotNone(step1.detection)
        assert step1.quad is not None and step1.detection is not None
        err1 = float(np.linalg.norm(step1.quad.mean(axis=0) - q1.mean(axis=0)))
        self.assertLess(err1, 10.0)
        out1, m1, _ = apply_face_blur(f1, [step1.detection], mode="contour", blur_factor=1.1)
        chg1, _ = count_changed_outside_mask(f1, out1, m1)
        self.assertEqual(chg1, 0)

        # Complete occlusion must NOT leave a phantom mask at old position
        f2, _ = render_card_frame((195.0, 130.0), 25.0, occlude=True)
        step2 = tracker.update(f2, 2)
        self.assertFalse(step2.visible)
        self.assertIsNone(step2.detection)

        # Returning moved + rotated card must re-acquire cleanly
        f3, q3 = render_card_frame((215.0, 138.0), -20.0)
        step3 = tracker.update(f3, 3)
        self.assertTrue(step3.visible)
        assert step3.quad is not None
        err3 = float(np.linalg.norm(step3.quad.mean(axis=0) - q3.mean(axis=0)))
        self.assertLess(err3, 12.0)


if __name__ == "__main__":
    unittest.main()

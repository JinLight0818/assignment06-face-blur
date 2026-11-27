"""Unit and CLI tests for faceblur package and blur_faces.py."""
from __future__ import annotations

import subprocess
import sys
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


if __name__ == "__main__":
    unittest.main()

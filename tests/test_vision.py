import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

from perception.calibration import IMAGE_SIZE, ROOT, fit_points, load_calibration, pixel_to_base
from perception.observation import build_cube_packet
from perception.vision import FrameStream


def point_rows():
    rows = []
    for i, (u, v) in enumerate([(20, 10), (620, 10), (620, 460), (20, 460), (320, 240)]):
        rows.append({"point_id": str(i), "u_px": u, "v_px": v, "x_base_m": 0.1 + 0.0005*u,
                     "y_base_m": 0.1 - 0.0005*v, "split": "fit" if i < 4 else "validation"})
    return rows


class CalibrationTests(unittest.TestCase):
    def test_cli_writes_reloadable_calibration_and_held_out_error(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path, output, errors = (Path(folder) / name for name in ("points.csv", "out.yaml", "errors.csv"))
            rows = point_rows()
            rows[-1]["x_base_m"] += 0.003
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            subprocess.run([sys.executable, "-B", "-m", "perception.calibration", "--points", str(csv_path),
                            "--output", str(output), "--errors", str(errors)], cwd=ROOT, check=True,
                           capture_output=True)
            matrix = load_calibration(output)
            np.testing.assert_allclose(pixel_to_base(matrix, [[320, 240]])[0], [0.26, -0.02], atol=1e-6)
            with errors.open(encoding="utf-8") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual([r["point_id"] for r in records], ["4"])
            self.assertAlmostEqual(float(records[0]["error_mm"]), 3.0, places=3)
            self.assertAlmostEqual(yaml.safe_load(output.read_text())["validation_error_mm"]["max"], 3, places=3)

    def test_invalid_measurements_and_unmeasured_template(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "calibration.yaml"
            template.write_text("calibrated: false\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Fit measured calibration points"):
                load_calibration(template)
        rows = point_rows()
        for bad in (rows[:4], rows + [rows[0]], [dict(r, v_px=20) for r in rows],
                    [dict(r, u_px=float("nan")) for r in rows]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fit_points(bad)


class ObservationTests(unittest.TestCase):
    # Different scale in x and y, reversed image y and a nonzero base offset.
    matrix = np.array([[0.0005, 0, 0.15], [0, -0.0004, 0.09], [0, 0, 1.]])
    xy = np.array([0.30, -0.006])
    bbox = [255, 192, 345, 288]

    def frame(self, angle, half_side=0.0125):
        c, s = math.cos(angle), math.sin(angle)
        corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * half_side
        uv = pixel_to_base(np.linalg.inv(self.matrix), corners @ np.array([[c,s], [-s,c]]) + self.xy)
        frame = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), np.uint8)
        cv2.fillConvexPoly(frame, uv.round().astype(np.int32), (40, 210, 80))
        return frame

    def packet(self, frame, detection):
        return build_cube_packet(frame, detection, self.matrix, 7, 12.5,
                                 confidence_threshold=0.6, side_m=0.025, side_tolerance=0.22)

    def test_base_frame_pose_for_rotations_including_square_symmetry(self):
        for angle in [0.0, 0.39, -0.55, 0.39 + math.pi/2]:
            with self.subTest(angle=angle):
                packet = self.packet(self.frame(angle), {"bbox": self.bbox, "confidence": 0.94})
                self.assertTrue(packet["valid"], packet)
                self.assertEqual((packet["seq"], packet["capture_stamp_sec"], packet["frame_id"]),
                                 (7, 12.5, "base_link"))
                np.testing.assert_allclose([packet["x_m"], packet["y_m"]], self.xy, atol=0.001)
                self.assertLess(abs(math.remainder(packet["yaw_rad"] - angle, math.pi/2)), 0.04)
                self.assertAlmostEqual(packet["top_face_area_px2"], 3125, delta=170)
                json.dumps(packet, allow_nan=False)

    def test_cube_and_board_with_equal_luminance(self):
        frame = self.frame(0.39)
        face = frame.any(axis=2)
        frame[face] = (0, 0, 255)
        frame[~face] = (0, 130, 0)
        packet = self.packet(frame, {"bbox": self.bbox, "confidence": 0.94})
        self.assertTrue(packet["valid"])

    def test_oblique_camera_with_projective_calibration(self):
        self.matrix = np.array([[0.0007, 0.00005, 0.11], [0.00004, -0.00046, 0.095],
                                [0.0007, -0.0004, 1.0]])
        frame = self.frame(0.5)
        ys, xs = np.nonzero(frame.any(axis=2))
        bbox = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        packet = self.packet(frame, {"bbox": bbox, "confidence": 0.93})
        self.assertTrue(packet["valid"], packet)
        np.testing.assert_allclose([packet["x_m"], packet["y_m"]], self.xy, atol=0.001)
        self.assertLess(abs(math.remainder(packet["yaw_rad"] - 0.5, math.pi/2)), 0.045)


    def test_purple_face_crossing_checkerboard_boundary(self):
        frame = np.full((480, 640, 3), 85, np.uint8)
        frame[:353, :300] = frame[353:, 300:] = 220
        frame[343:364, 292:309] = (125, 85, 108)
        matrix = np.diag([0.025/16, 0.025/20, 1.])
        det = {"bbox": [290, 341, 310, 365], "confidence": 0.92}

        def packet(target):
            return build_cube_packet(frame, det, matrix, 1, 0, confidence_threshold=0.6,
                                     side_m=0.025, side_tolerance=0.22, target_class=target)

        self.assertFalse(packet("red_cube")["valid"])
        self.assertTrue(packet("purple_cube")["valid"])
        # A narrow colour fringe at a checkerboard edge adds two corners.
        frame[351:354, 309:313] = (125, 85, 108)
        self.assertTrue(packet("purple_cube")["valid"])
        frame[353:, 292:309] = 85
        self.assertFalse(packet("purple_cube")["valid"])

    def test_shadow_edge_requires_strong_purple_interior(self):
        frame = np.full((480, 640, 3), 85, np.uint8)
        frame[343:364, 292:309] = (105, 85, 105)
        det = {"bbox": [290, 341, 310, 365], "confidence": 0.92}

        def packet():
            return build_cube_packet(frame, det, np.diag([0.025/16, 0.025/20, 1.]),
                                     1, 0, confidence_threshold=0.6, side_m=0.025,
                                     side_tolerance=0.22, target_class="purple_cube")

        self.assertFalse(packet()["valid"])
        frame[343:364, 297:309] = (125, 85, 108)
        self.assertTrue(packet()["valid"])

    def test_unreliable_views_publish_nulls(self):
        good = self.frame(0)
        partial = good.copy()
        partial[235:, :, :] = 0
        det = {"bbox": self.bbox, "confidence": 0.95}
        for frame, detection in [(good, None), (good, dict(det, confidence=0.2)), (good, dict(det, confidence=np.nan)),
                                 (good, dict(det, bbox=[0,0,8,8])), (partial, det), (good[:200], det),
                                 (self.frame(0, 0.006), det), (np.zeros_like(good), det)]:
            with self.subTest(detection=detection):
                packet = self.packet(frame, detection)
                self.assertFalse(packet["valid"])
                self.assertEqual([packet[key] for key in ("x_m", "y_m", "yaw_rad", "top_face_area_px2")], [None]*4)
                json.dumps(packet, allow_nan=False)


class FrameStreamTests(unittest.TestCase):
    def test_capture_age_order_and_recovery(self):
        stream = FrameStream(0.25)
        calls = []
        def observe(seq, stamp):
            calls.append((seq, stamp))
            return {"valid": True}
        for stamp in (0, 100_000_000, 2_000_000_000):
            self.assertFalse(stream.process(stamp, lambda: 1_000_000_000, observe)["valid"])
        self.assertTrue(stream.process(1_000_000_000, lambda: 1_100_000_000, observe)["valid"])
        self.assertFalse(stream.process(1_000_000_000, lambda: 1_150_000_000, observe)["valid"])
        now = iter([1_210_000_000, 1_600_000_000])
        result = stream.process(1_200_000_000, lambda: next(now), observe)
        self.assertEqual(result["reason"], "stale_after_inference")
        stream.last_arrival -= 1
        self.assertEqual(stream.timeout()["reason"], "camera_timeout")
        self.assertIsNone(stream.timeout())
        self.assertTrue(stream.process(2_000_000_000, lambda: 2_010_000_000, observe)["valid"])
        self.assertEqual(calls, [(4, 1.0), (6, 1.2), (8, 2.0)])


if __name__ == "__main__":
    unittest.main()

"""검은 칸 위·45도 보라색 큐브: 바닥과 밝기가 같고 옆면이 보여도 윗면 중심과 각도를 찾는다 (12/19)."""
import math

import cv2
import numpy as np
import pytest

from perception.observation import build_cube_packet, estimate_pose, fit_purple_square

SCALE = 0.025 / 19                  # 실제 사진처럼 한 변 약 19픽셀
MATRIX = np.diag([SCALE, SCALE, 1.0])


def picture(yaw, *, red=False, cover=False):
    frame = np.full((480, 640, 3), 88, np.uint8)
    c, s = math.cos(yaw), math.sin(yaw)
    top = 9.5 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) @ np.array([[c, s], [-s, c]]) + [300.0, 350.0]
    side = cv2.convexHull(np.r_[top, top + [4, 6]].astype(np.float32))
    cv2.fillConvexPoly(frame, np.round(side * 16).astype(np.int32), (72, 52, 66), cv2.LINE_AA, 4)
    cv2.fillConvexPoly(frame, np.round(top * 16).astype(np.int32), (122, 78, 112), cv2.LINE_AA, 4)
    if red:
        cv2.circle(frame, (300, 331), 6, (50, 40, 200), -1)
    if cover:
        frame[330:372, 300:325] = 200
    noise = np.random.default_rng(4).normal(0, 2, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


BOX = [285, 335, 319, 372]


@pytest.mark.parametrize('degrees', [0, 20, 45, 70])
@pytest.mark.parametrize('red', [False, True])
def test_position_and_angle(degrees, red):
    pose = fit_purple_square(picture(math.radians(degrees), red=red), BOX, MATRIX, 0.025)
    assert pose is not None
    np.testing.assert_allclose(pose[0], [300 * SCALE, 350 * SCALE], atol=0.003)
    assert abs(math.degrees(math.remainder(pose[1] - math.radians(degrees), math.pi / 2))) < 10


def test_covered_cube_and_empty_board_are_rejected():
    assert fit_purple_square(picture(0.7, cover=True), BOX, MATRIX, 0.025) is None
    assert fit_purple_square(np.full((480, 640, 3), 88, np.uint8), BOX, MATRIX, 0.025) is None


def test_only_purple_cube_uses_the_colour_fit(monkeypatch):
    calls = []
    monkeypatch.setattr('perception.observation.fit_purple_square', lambda *a: calls.append(a))
    blank = np.full((480, 640, 3), 88, np.uint8)
    for target in ('red_cube', 'purple_cube'):
        build_cube_packet(blank, {'bbox': BOX, 'confidence': 0.9}, MATRIX, 1, 0., confidence_threshold=0.35,
                          side_m=0.025, side_tolerance=0.22, target_class=target)
    assert len(calls) == 1
    assert estimate_pose(blank, BOX, MATRIX, 0.025, 0.22) is None

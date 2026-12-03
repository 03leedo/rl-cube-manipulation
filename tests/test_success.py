"""성공 판정 회귀 검사 (practice.md 11.2 표 + 추가 사례)."""

import numpy as np
import pytest

from learning.env import (Contacts, CubePose, SuccessConfig, SuccessTracker, cube_bottom_corners,
                          corners_inside_square, tilt_from_quaternion, yaw_from_quaternion)

CFG = SuccessConfig()
REST_Z = CFG.surface_z + CFG.cube_half_size           # 안착 시 큐브 중심 높이
LIFT_Z = REST_Z + 0.02                                 # 밑면이 20 mm 떠 있음
GOAL = np.array([0.390, 0.0])
DT = 0.1


def sample(xy=GOAL, z=REST_Z, yaw=0.0, open_=True, jaw=False, surface=None, tilt=0.0):
    if surface is None:
        surface = abs(z - REST_Z) < 1e-6
    return (CubePose(np.array([xy[0], xy[1], z]), yaw, tilt),
            Contacts(fixed_jaw=jaw, moving_jaw=jaw, surface=surface), open_)


def run(tracker, samples, start=0.0, dt=DT):
    t, status = start, None
    for pose, contacts, open_ in samples:
        t += dt
        status = tracker.update(pose, contacts, open_, t)
    return status


def lifted_tracker():
    tracker = SuccessTracker(CFG)
    run(tracker, [sample(xy=(0.30, 0.0), z=LIFT_Z, open_=False, jaw=True)])
    assert tracker.lifted
    return tracker


def test_corners_axis_aligned():
    assert corners_inside_square(cube_bottom_corners(GOAL, 0.0, 0.0125), CFG.goal_x, CFG.goal_y)


def test_rotated_cube_margin_is_smaller():
    # 45도면 반대각선 17.7 mm라 10 mm만 어긋나도 꼭짓점이 밖으로 나간다.
    shifted = GOAL + [0.010, 0.0]
    assert corners_inside_square(cube_bottom_corners(shifted, 0.0, 0.0125), CFG.goal_x, CFG.goal_y)
    assert not corners_inside_square(cube_bottom_corners(shifted, np.pi / 4, 0.0125), CFG.goal_x, CFG.goal_y)


def test_yaw_and_tilt_from_quaternion():
    yaw = 0.7
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    assert yaw_from_quaternion(q) == pytest.approx(yaw)
    assert tilt_from_quaternion(q) == pytest.approx(0.0, abs=1e-9)
    tilt = 0.3
    q = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]
    assert tilt_from_quaternion(q) == pytest.approx(tilt)
    q = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]           # 옆면이 위로 = 기울기 0
    assert tilt_from_quaternion(q) == pytest.approx(0.0, abs=1e-6)


# --- practice.md 11.2 판정 회귀 표 ---------------------------------------------------

def test_center_inside_but_corner_outside_is_not_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample(xy=GOAL + [0.020, 0.0])] * 30, start=DT)
    assert not status.bottom_inside and not status.success


def test_still_holding_in_goal_is_not_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample(open_=False, jaw=True)] * 30, start=DT)
    assert not status.released and not status.success


def test_pushed_without_lift_is_not_success():
    tracker = SuccessTracker(CFG)
    status = run(tracker, [sample()] * 30)
    assert not status.lifted and not status.success


def test_released_in_air_is_not_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample(z=LIFT_Z)] * 30, start=DT)
    assert not status.supported and not status.success


# 유지 시간은 조건을 처음 관찰한 샘플부터 센다 (PhaseController와 동일). N개 연속 샘플 = (N-1)*dt.

def test_hold_1_9_seconds_is_not_yet_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample()] * 20, start=DT)
    assert status.hold_elapsed_s == pytest.approx(1.9)
    assert not status.success


def test_hold_break_resets_timer():
    tracker = lifted_tracker()
    status = run(tracker, [sample()] * 11 + [sample(xy=(0.33, 0.0))] + [sample()] * 16, start=DT)
    assert status.hold_elapsed_s == pytest.approx(1.5)
    assert not status.success


def test_normal_place_and_two_second_hold_is_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample()] * 21, start=DT)
    assert status.success
    assert status.success_time_s == pytest.approx(2.2)


def test_hold_completed_after_time_limit_is_failure():
    tracker = SuccessTracker(CFG)
    status = run(tracker, [sample(xy=(0.30, 0.0), z=LIFT_Z, open_=False, jaw=True)] * 280)  # 28.0 s
    status = run(tracker, [sample()] * 25, start=28.0)                                   # 2.4 s 유지
    assert not status.success
    assert status.hold_after_time_limit


def test_hold_completed_exactly_at_time_limit_is_success():
    tracker = SuccessTracker(CFG)
    run(tracker, [sample(xy=(0.30, 0.0), z=LIFT_Z, open_=False, jaw=True)] * 279)        # 27.9 s
    status = run(tracker, [sample()] * 21, start=27.9)                                   # 30.0 s에 2.0 s
    assert status.success


# --- 추가 사례 ----------------------------------------------------------------------

def test_open_but_touching_is_not_success():
    tracker = lifted_tracker()
    status = run(tracker, [sample(jaw=True)] * 30, start=DT)
    assert not status.success


def test_tilted_cube_is_not_supported():
    tracker = lifted_tracker()
    status = run(tracker, [sample(tilt=0.3)] * 30, start=DT)
    assert not status.supported and not status.success


def test_success_is_latched():
    tracker = lifted_tracker()
    run(tracker, [sample()] * 21, start=DT)
    status = run(tracker, [sample(xy=(0.30, 0.0))], start=2.2)
    assert status.success

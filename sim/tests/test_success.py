import numpy as np
import pytest

from pickplace_sac.success import (
    CubeState,
    SuccessConfig,
    SuccessTracker,
    cube_bottom_corners,
    corners_inside_square,
    yaw_from_quaternion,
)

CFG = SuccessConfig()
REST_Z = CFG.surface_z + CFG.cube_half_size           # cube centre when resting
LIFT_Z = REST_Z + 0.02                                 # bottom 20 mm above surface
GOAL = np.array([0.390, 0.0])
DT = 0.1


def state(xy=GOAL, z=REST_Z, yaw=0.0, open_=True, contact=False):
    return CubeState(center=np.array([xy[0], xy[1], z]), yaw=yaw,
                     gripper_open=open_, jaw_contact=contact)


def run(tracker, states, dt=DT, start=0.0):
    t = start
    for s in states:
        t += dt
        tracker.update(s, dt, t)
    return tracker


def lifted_tracker():
    tracker = SuccessTracker(CFG)
    run(tracker, [state(xy=(0.30, 0.0), z=LIFT_Z, open_=False, contact=True)])
    assert tracker.lifted
    return tracker


def test_corners_axis_aligned():
    corners = cube_bottom_corners(GOAL, 0.0, 0.0125)
    assert corners_inside_square(corners, CFG.goal_x, CFG.goal_y)


def test_rotated_cube_margin_is_smaller():
    # 45 deg: half-diagonal 17.7 mm, so a 10 mm offset leaves a corner outside.
    shifted = GOAL + [0.010, 0.0]
    assert corners_inside_square(cube_bottom_corners(shifted, 0.0, 0.0125), CFG.goal_x, CFG.goal_y)
    assert not corners_inside_square(cube_bottom_corners(shifted, np.pi / 4, 0.0125), CFG.goal_x, CFG.goal_y)


def test_yaw_from_quaternion():
    yaw = 0.7
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    assert yaw_from_quaternion(q) == pytest.approx(yaw)


def test_success_after_two_seconds_hold():
    tracker = lifted_tracker()
    run(tracker, [state()] * 19, start=DT)
    assert not tracker.succeeded
    run(tracker, [state()], start=2.0)
    assert tracker.succeeded


def test_momentary_entry_is_not_success():
    tracker = lifted_tracker()
    run(tracker, [state()] * 10 + [state(xy=(0.33, 0.0))] + [state()] * 10, start=DT)
    assert not tracker.succeeded


def test_holding_in_gripper_is_not_success():
    tracker = lifted_tracker()
    run(tracker, [state(open_=False, contact=True)] * 30, start=DT)
    assert not tracker.succeeded


def test_open_but_touching_is_not_success():
    tracker = lifted_tracker()
    run(tracker, [state(contact=True)] * 30, start=DT)
    assert not tracker.succeeded


def test_pushed_without_lift_is_not_success():
    tracker = SuccessTracker(CFG)
    run(tracker, [state()] * 30)
    assert not tracker.lifted
    assert not tracker.succeeded


def test_center_inside_but_corner_outside_is_not_success():
    tracker = lifted_tracker()
    run(tracker, [state(xy=GOAL + [0.020, 0.0])] * 30, start=DT)
    assert not tracker.succeeded


def test_cube_in_air_over_goal_is_not_success():
    tracker = lifted_tracker()
    run(tracker, [state(z=LIFT_Z)] * 30, start=DT)
    assert not tracker.succeeded


def test_hold_must_finish_within_time_limit():
    tracker = lifted_tracker()
    run(tracker, [state()] * 25, start=29.0)
    assert not tracker.succeeded

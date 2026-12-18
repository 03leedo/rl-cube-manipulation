"""Regression cases for the shared 34-input controller in final (2338ed8)."""
from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from robot.control import ControllerState
from robot.full_control import build_full_observation, make_controller


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / 'policies/final/fine9/config_resolved.yaml'
    return yaml.safe_load(path.read_text(encoding='utf-8'))


@pytest.fixture
def state():
    return ControllerState((.37, .001, .020), (.376, -.005, .008), math.pi / 8, 1.6707963, True)


def test_fine9_observation_order_after_grip_and_lag(config, state):
    controller = make_controller(config)
    grasp = replace(state, grasped=True, gripper_open=False)
    first, _ = controller.update(grasp, (1.2, -.5, .25, -.8, .5), .05)
    assert first.applied_action_xy == (1., -.5, .25, -.8, .5)
    # At the opening threshold, keep the old closing command and its age.
    second, _ = controller.update(state, (.25, .5, -.25, .5, -1.2), .15)
    assert second.target_position_m == pytest.approx((.3732, .001, .020))
    assert not second.gripper_open
    assert second.grasp_yaw_rad == pytest.approx(state.gripper_yaw_rad - .0075)
    measured = replace(state, eef_position_m=(.37, .001, .024), bottom_inside=True)
    expected = [
        .04, -.04, -.005/.15, .6, -.6, -.5,           # cube relative to measured centre
        .005/.15, .001/.15, -.004/.15, .5, .1, -.4,   # calibrated release point
        .014/.15, .005/.15, 1., .5, .1,                # unadjusted goal and height
        1., 1., -1., .1,                               # measured, held, commanded, age
        -.1/math.pi, -.5, 1., 0.,                      # wrist error and cube orientation
        .128, 0., -.16,                                # previous target relative to measurement
        .25, .5, -.25, -1., .4, 1.,                    # previous motion, height change, inside
    ]
    assert build_full_observation(controller, measured, config) == pytest.approx(expected, abs=1e-12)
    for i in range(5):
        controller.update(state, (0, 0, 0, .51, 0), .05)
        assert controller.held(state) == (i < 4)
    controller.reset()
    assert build_full_observation(controller, state, config) == build_full_observation(
        make_controller(config), state, config)


def test_saturated_motion_respects_radial_lead_height_and_wrapped_yaw(config, state):
    controller = make_controller(config)
    st = replace(state, gripper_yaw_rad=math.pi - .01, eef_position_m=(.30, 0., .07))
    controller.update(st, (1., -1., 1., -.5, 1.), .05)
    # The feedback crossed +/- pi. The requested turn is still small and positive.
    st = replace(st, gripper_yaw_rad=-math.pi + .005)
    command, _ = controller.update(st, (1., -1., 1., -.5, 1.), .05)
    assert command.grasp_yaw_rad == pytest.approx(st.gripper_yaw_rad + .015)
    for _ in range(24):
        command, _ = controller.update(st, (1., -1., 1., -.5, 1.), .05)
    radial = .018 / math.sqrt(2)
    assert command.target_position_m == pytest.approx((.30 + radial, -radial, .10))
    assert command.grasp_yaw_rad == pytest.approx(st.gripper_yaw_rad + .30)
    assert command.gripper_open
    low = replace(st, eef_position_m=(.30, 0., .020))
    command, _ = controller.update(low, (0., 0., 0., 0., 0.), .05)
    assert command.target_position_m[2] == pytest.approx(.060)
    for _ in range(20):
        command, _ = controller.update(low, (0., 0., -1., 0., 0.), .05)
    assert command.target_position_m[2] == pytest.approx(.0189)


@pytest.mark.parametrize('flags,reason', [({}, 'success'), ({'ik_valid': False}, 'ik_failure'),
                                          ({'valid': False, 'ik_valid': False}, 'invalid_observation'),
                                          ({'bottom_inside': False}, 'time_limit')])
def test_terminal_precedence_and_command_freeze(config, state, flags, reason):
    config['task'].update(time_limit_s=.25, hold_time_s=.10)
    controller = make_controller(config)
    action = (0., 0., 0., 1., 0.)
    controller.update(replace(state, grasped=True, lifted=True, gripper_open=False), action, .05)
    placed = replace(state, released=True, supported=True, bottom_inside=True)
    controller.update(placed, action, .05)
    controller.interrupt_hold()
    controller.update(placed, action, .05)
    before, _ = controller.update(placed, action, .05)
    assert not before.done and controller.hold_elapsed_s == pytest.approx(.05)
    result, _ = controller.update(replace(placed, **flags), action, .05)
    assert result.done and not result.enabled and result.reason == reason
    assert result.success == (reason == 'success')
    assert controller.update(state, action, .05)[0] is result

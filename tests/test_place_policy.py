"""SAC가 맡는 내려놓기: XY 잔차만 정하고 높이·여는 조건·후퇴는 규칙 그대로."""
import math

import pytest

from robot.control import Phase, PhaseController
from tests.test_phase_controller import config, state

PHASES = (Phase.APPROACH, Phase.TRANSPORT, Phase.LOWER_RELEASE)


def to_lower(controller):
    for obs in (state(eef_position_m=(0.30, 0.0, 0.12)),
                state(eef_position_m=(0.30, 0.0, 0.02)),
                state(eef_position_m=(0.30, 0.0, 0.02), gripper_open=False, grasped=True),
                state(eef_position_m=(0.30, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True),
                state(eef_position_m=(0.39, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True)):
        controller.update(obs, (0, 0), 0.05)
    assert controller.phase == Phase.LOWER_RELEASE


def test_place_residual_requires_lower_release_phase():
    with pytest.raises(ValueError):
        config(place_residual_scale_m=0.004)
    with pytest.raises(ValueError):
        config(policy_phases=PHASES)
    config(policy_phases=PHASES, place_residual_scale_m=0.004)


def test_policy_shifts_place_target_then_holds_it_while_opening():
    c = PhaseController(config(policy_phases=PHASES, place_residual_scale_m=0.004))
    to_lower(c)
    assert c.policy_active
    low = state(eef_position_m=(0.39, 0.0, 0.10), gripper_open=False, grasped=True)
    cmd, _ = c.update(low, (1, -0.5), 0.05)
    assert cmd.policy_used and cmd.target_position_m[2] == pytest.approx(0.02)
    assert cmd.target_position_m[:2] == pytest.approx((0.394, -0.002))
    # The old place point no longer opens the jaws; the learned one does.
    cmd, _ = c.update(replace_xy(low, 0.39, 0.0, 0.02), (1, -0.5), 0.05)
    assert not cmd.gripper_open
    cmd, _ = c.update(replace_xy(low, 0.394, -0.002, 0.02), (1, -0.5), 0.05)
    assert cmd.gripper_open and not c.policy_active and not cmd.policy_used
    # While opening, a different action cannot move the jaws sideways.
    cmd, _ = c.update(replace_xy(low, 0.394, -0.002, 0.02), (-1, 1), 0.05)
    assert cmd.target_position_m[:2] == pytest.approx((0.394, -0.002))


def test_rule_place_unchanged_without_policy():
    c = PhaseController(config())
    to_lower(c)
    assert not c.policy_active
    cmd, _ = c.update(state(eef_position_m=(0.39, 0.0, 0.10), gripper_open=False, grasped=True), (1, 1), 0.05)
    assert cmd.target_position_m[:2] == pytest.approx((0.39, 0.0))


def replace_xy(s, x, y, z):
    from dataclasses import replace
    return replace(s, eef_position_m=(x, y, z))


def to_retreat(controller):
    to_lower(controller)
    low = state(eef_position_m=(0.39, 0.0, 0.02), gripper_open=False, grasped=True)
    controller.update(low, (0, 0), 0.05)
    controller.update(replace_xy(state(released=True), 0.39, 0.0, 0.02), (0, 0), 0.05)
    assert controller.phase == Phase.RETREAT


def test_real_retreat_ends_after_small_rise_when_arm_sags():
    # 12/18 실물: 놓은 뒤 운반 높이까지 못 올라가고 수 mm만 올라옴.
    c = PhaseController(config(retreat_min_rise_m=0.005))
    to_retreat(c)
    c.update(replace_xy(state(released=True), 0.39, 0.0, 0.022), (0, 0), 0.05)
    assert c.phase == Phase.RETREAT
    c.update(replace_xy(state(released=True), 0.39, 0.0, 0.026), (0, 0), 0.05)
    assert c.phase == Phase.HOLD


def test_retreat_rise_needs_place_xy_and_is_off_by_default():
    c = PhaseController(config(retreat_min_rise_m=0.005))
    to_retreat(c)
    c.update(replace_xy(state(released=True), 0.40, 0.0, 0.03), (0, 0), 0.05)
    assert c.phase == Phase.RETREAT                 # XY가 놓은 자리에서 1 cm 벗어남
    c = PhaseController(config())
    to_retreat(c)
    c.update(replace_xy(state(released=True), 0.39, 0.0, 0.03), (0, 0), 0.05)
    assert c.phase == Phase.RETREAT                 # 시뮬 기본: 운반 높이까지 올라가야 함

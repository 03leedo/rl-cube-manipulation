"""full 모드(#73): 정책이 XYZ 이동과 집게 시점을 정하고, 단계는 측정 사건으로만 바뀐다."""
from dataclasses import replace

import pytest

from learning.full_env import full_config
from robot.control import Phase
from robot.full_control import (FULL_OBSERVATION_SIZE, FullController, build_full_observation)
from tests.test_phase_controller import state

CFG = full_config()
GRASP_Z = CFG['control']['grasp_height_m']
SCALE = CFG['control']['full']['action_scale_m']
OPEN, CLOSE = 1.0, -1.0


def at(x, y, z, **changes):
    return state(eef_position_m=(x, y, z), cube_position_m=(0.30, 0.0, 0.0125), **changes)


def test_action_moves_grasp_centre_and_clamps_height():
    c = FullController(CFG)
    cmd, phase = c.update(at(0.25, 0.0, 0.06), (1, -0.5, 0.25, OPEN), 0.05)
    assert phase == Phase.APPROACH and cmd.policy_used and cmd.gripper_open
    assert cmd.target_position_m == pytest.approx((0.25 + SCALE, -0.5 * SCALE, 0.06 + 0.25 * SCALE))
    cmd, _ = c.update(at(0.25, 0.0, GRASP_Z - 0.003), (0, 0, -1, OPEN), 0.05)
    assert cmd.target_position_m[2] == pytest.approx(c.min_height)
    cmd, _ = c.update(at(0.25, 0.0, c.max_height), (0, 0, 1, OPEN), 0.05)
    assert cmd.target_position_m[2] == pytest.approx(c.max_height)


def test_gripper_hysteresis_keeps_last_command():
    c = FullController(CFG)
    c.update(at(0.30, 0.0, GRASP_Z), (0, 0, 0, 0.3), 0.05)
    assert c.phase == Phase.APPROACH          # 0.3은 닫기 명령이 아니다
    cmd, _ = c.update(at(0.30, 0.0, GRASP_Z), (0, 0, 0, CLOSE), 0.05)
    assert c.phase == Phase.CLOSE and not cmd.gripper_open
    c.update(at(0.30, 0.0, GRASP_Z, gripper_open=False), (0, 0, 0, 0.2), 0.05)
    assert c.phase == Phase.CLOSE             # 중간값은 닫기를 유지


def test_open_during_close_returns_to_approach():
    c = FullController(CFG)
    c.update(at(0.30, 0.0, GRASP_Z), (0, 0, 0, CLOSE), 0.05)
    c.update(at(0.30, 0.0, GRASP_Z, gripper_open=False), (0, 0, 0, OPEN), 0.05)
    assert c.phase == Phase.APPROACH and c._grasp_yaw is None


def test_full_cycle_by_events_then_rule_retreat():
    c = FullController(CFG)
    held = dict(gripper_open=False, grasped=True)
    c.update(at(0.30, 0.0, GRASP_Z), (0, 0, 0, CLOSE), 0.05)
    c.update(at(0.30, 0.0, GRASP_Z, **held), (0, 0, 0, CLOSE), 0.05)
    assert c.phase == Phase.LIFT
    c.update(at(0.30, 0.0, 0.07, lifted=True, **held), (0, 0, 1, CLOSE), 0.05)
    assert c.phase == Phase.TRANSPORT
    cmd, _ = c.update(at(0.39, 0.0, GRASP_Z, lifted=True, **held), (0, 0, 0, OPEN), 0.05)
    assert c.phase == Phase.LOWER_RELEASE and cmd.gripper_open and not c.policy_active
    # 여는 동안 다른 행동은 무시하고 놓은 자리를 유지한다.
    cmd, _ = c.update(at(0.39, 0.0, GRASP_Z, gripper_open=True, released=True), (1, 1, 1, CLOSE), 0.05)
    assert c.phase == Phase.RETREAT and not cmd.policy_used
    assert cmd.target_position_m == pytest.approx((0.39, 0.0, CFG['control']['transport_height_m']))


def test_grasp_lost_during_transport_fails():
    c = FullController(CFG)
    c.update(at(0.30, 0.0, GRASP_Z), (0, 0, 0, CLOSE), 0.05)
    c.update(at(0.30, 0.0, GRASP_Z, gripper_open=False, grasped=True), (0, 0, 0, CLOSE), 0.05)
    cmd, _ = c.update(at(0.30, 0.0, 0.03, gripper_open=False), (0, 0, 1, CLOSE), 0.05)
    assert cmd.done and cmd.reason == 'grasp_lost'


def test_observation_shape_and_range():
    c = FullController(CFG)
    obs = build_full_observation(c, at(0.10, 0.2, 0.15), CFG)
    assert len(obs) == FULL_OBSERVATION_SIZE and all(-1 <= v <= 1 for v in obs)
    assert obs[:3] == [1.0, 0.0, 0.0] and obs[17] == 1.0 and obs[25] == 0.0


def test_rejects_non_full_config():
    with pytest.raises(ValueError):
        FullController({**CFG, 'control': {**CFG['control'], 'action_size': 2}})


def test_close_holds_grasp_point_and_only_gripper_is_policy():
    c = FullController(CFG)
    c.update(at(0.30, 0.01, GRASP_Z), (0, 0, 0, CLOSE), 0.05)
    cmd, _ = c.update(at(0.31, 0.02, GRASP_Z, gripper_open=False), (1, 1, 1, CLOSE), 0.05)
    assert c.phase == Phase.CLOSE and cmd.policy_used
    assert cmd.target_position_m == pytest.approx((0.30, 0.01, GRASP_Z))   # 닫기로 정한 자리, 잡는 높이
    assert c.previous_action == (0.0, 0.0, 0.0, CLOSE)


# 집게 규칙(행동 3개): SAC는 XYZ만, 닫기·열기는 위치 조건 (강의 Week 11~12 구성)
CFG3 = full_config(gripper='rule')
Z_TOL = CFG3['control']['z_tolerance_m']


def at3(x, y, z, **changes):
    """집게 규칙 시험용: 손목이 접근 목표 방향(시뮬 설정은 큐브 yaw 0에서 pi/2)에 맞은 상태."""
    return at(x, y, z, gripper_yaw_rad=1.5707963267948966, **changes)


def test_rule_gripper_closes_only_at_grasp_point():
    c = FullController(CFG3)
    assert c.ACTION_SIZE == 3 and c.gripper_rule
    c.update(at3(0.30, 0.0, GRASP_Z + Z_TOL + 0.005), (0, 0, -1), 0.05)
    assert c.phase == Phase.APPROACH                     # 아직 높다
    c.update(at3(0.31, 0.0, GRASP_Z), (0, 0, 0), 0.05)
    assert c.phase == Phase.APPROACH                     # XY가 벗어남
    cmd, _ = c.update(at3(0.30, 0.0, GRASP_Z), (0, 0, 0), 0.05)
    assert c.phase == Phase.CLOSE and not cmd.gripper_open


def test_rule_gripper_closes_when_arm_stalls_above_grasp_height():
    c = FullController(CFG3)
    z = GRASP_Z + Z_TOL + 0.004                          # 실물처럼 이 높이에서 더 못 내려감
    for _ in range(5):                                   # 0.25 s 동안 그대로
        c.update(at3(0.30, 0.0, z), (0, 0, -1), 0.05)
        assert c.phase == Phase.APPROACH
    c.update(at3(0.30, 0.0, z), (0, 0, -1), 0.05)
    assert c.phase == Phase.CLOSE


def test_rule_gripper_opens_at_place_after_lift():
    c = FullController(CFG3)
    held = dict(gripper_open=False, grasped=True)
    c.update(at3(0.30, 0.0, GRASP_Z), (0, 0, 0), 0.05)
    c.update(at3(0.30, 0.0, GRASP_Z, **held), (0, 0, 0), 0.05)
    c.update(at3(0.30, 0.0, 0.07, lifted=True, **held), (0, 0, 1), 0.05)
    assert c.phase == Phase.TRANSPORT
    place = c.place_xy
    c.update(at3(*place, 0.07, lifted=True, **held), (0, 0, -1), 0.05)
    assert c.phase == Phase.TRANSPORT
    cmd, _ = c.update(at3(*place, CFG3['control']['place_height_m'], lifted=True, **held), (0, 0, 0), 0.05)
    assert c.phase == Phase.LOWER_RELEASE and cmd.gripper_open


def test_rule_gripper_observation_has_three_previous_actions():
    c = FullController(CFG3)
    obs = build_full_observation(c, at3(0.10, 0.2, 0.15), CFG3)
    assert len(obs) == CFG3['observation']['size'] == 25

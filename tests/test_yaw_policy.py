"""행동 5개: 집게·손목 명령은 정책 출력으로만 정해지고 규칙이 덮어쓰지 않는다."""
import math

import numpy as np
import pytest

from learning.full_env import FullEnv, full_config
from learning.full_expert import ExpertPolicy
from robot.control import Phase
from robot.full_control import YAW_OBSERVATION_SIZE, FullController, build_full_observation
from tests.test_phase_controller import state

CFG = full_config(gripper='policy_yaw')
Z = CFG['control']['grasp_height_m']
SCALE = CFG['control']['full']['yaw_scale_rad']
HELD = dict(gripper_open=False, grasped=True)


def at(x, y, z, cube=(0.30, 0.0, 0.0125), **kw):
    return state(eef_position_m=(x, y, z), cube_position_m=cube, **kw)


def holding():
    c = FullController(CFG)
    c.update(at(0.30, 0.0, Z, gripper_yaw_rad=1.5), (0, 0, 0, -1, 0), 0.05)
    c.update(at(0.30, 0.0, Z, gripper_yaw_rad=1.5, **HELD), (0, 0, 0, -1, 0), 0.05)
    assert c.phase == Phase.LIFT
    return c


@pytest.mark.parametrize('grip, opened', [(1.0, True), (-1.0, False)])
def test_approach_command_does_not_depend_on_cube(grip, opened):
    """큐브가 어디에 어떤 각도로 있어도 같은 행동이면 같은 명령이다(규칙 개입 없음)."""
    commands = []
    for cube, yaw in [((0.30, 0.0, 0.0125), 0.0), ((0.25, 0.08, 0.0125), 0.7), ((0.35, -0.05, 0.0125), -1.2)]:
        c = FullController(CFG)
        cmd, phase = c.update(at(0.30, 0.0, Z, cube, cube_yaw_rad=yaw, gripper_yaw_rad=1.0), (0.2, 0, 0, grip, 0.5), 0.05)
        commands.append((cmd.target_position_m, cmd.grasp_yaw_rad, cmd.gripper_open, phase))
    assert commands[0] == commands[1] == commands[2]
    assert commands[0][2] is opened
    if opened:
        assert commands[0][1] == pytest.approx(1.0 + 0.5 * SCALE)


def test_grasp_point_alone_never_closes_gripper():
    c = FullController(CFG)
    for _ in range(10):
        cmd, phase = c.update(at(0.30, 0.0, Z, gripper_yaw_rad=math.pi / 2), (0, 0, -1, 0, 0), 0.05)
    assert cmd.gripper_open and phase == Phase.APPROACH


def test_transport_wrist_and_release_follow_policy():
    c = holding()
    place = c.place_xy
    cmd, phase = c.update(at(*place, Z, gripper_yaw_rad=1.2, lifted=True, **HELD), (0, 0, 0, 0, -1), 0.05)
    assert phase == Phase.TRANSPORT and not cmd.gripper_open        # 놓을 점이어도 정책이 열기 전에는 안 연다
    assert cmd.grasp_yaw_rad == pytest.approx(1.2 - SCALE)
    assert cmd.grasp_yaw_period_rad == pytest.approx(2 * math.pi)
    cmd, phase = c.update(at(*place, Z, gripper_yaw_rad=1.1, lifted=True, **HELD), (0, 0, 0, 1, 0), 0.05)
    assert phase == Phase.LOWER_RELEASE and cmd.gripper_open and cmd.grasp_yaw_rad == pytest.approx(1.1)


def test_observation_size_and_range():
    c = FullController(CFG)
    obs = build_full_observation(c, at(0.1, 0.2, 0.15, gripper_yaw_rad=-2.0), CFG)
    assert len(obs) == YAW_OBSERVATION_SIZE and all(-1 <= v <= 1 for v in obs)
    with pytest.raises(ValueError):
        build_full_observation(c, at(0.1, 0.2, 0.15), full_config(gripper='policy'))


def test_demo_script_can_finish_with_five_actions():
    env = FullEnv(config=CFG)
    try:
        done = 0
        for seed in range(3):
            obs, info = env.reset(seed=seed)
            assert obs.shape == (YAW_OBSERVATION_SIZE,)
            over = False
            while not over:
                action = ExpertPolicy(env).predict(obs)[0]
                assert action.shape == (5,) and np.all(np.abs(action) <= 1)
                obs, _, term, trunc, info = env.step(action)
                over = term or trunc
            done += info['success']
        assert done >= 2
    finally:
        env.close()

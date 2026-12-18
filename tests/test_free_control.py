"""단계 없는 정책: 단계가 입력·명령에 없고, 같은 식 하나로 움직인다."""
import math
from dataclasses import replace

import numpy as np
import pytest

from learning.full_env import full_config
from robot.control import ControllerState, Phase
from robot.free_control import FREE_SIZE, FREE_VERSION
from robot.full_control import FullController, build_full_observation, make_controller


def config():
    cfg = full_config(gripper='policy_all')
    cfg['observation'].update(version=FREE_VERSION, size=FREE_SIZE)
    cfg['control']['full'].update(lead_xy_m=0.01, lead_z_m=0.015, lead_yaw_rad=0.3)
    return cfg


def state(**kw):
    base = dict(eef_position_m=(0.25, 0.0, 0.05), cube_position_m=(0.30, 0.0, 0.008), cube_yaw_rad=0.2,
                gripper_yaw_rad=math.pi / 2, gripper_open=True)
    return ControllerState(**{**base, **kw})


def test_phase_never_changes_observation_or_command():
    cfg = config()
    for st in (state(), state(grasped=True, gripper_open=False, lifted=True)):
        seen = []
        for phase in Phase:
            c = make_controller(cfg)
            c.phase = phase
            obs = build_full_observation(c, st, cfg)
            cmd, _ = c.update(st, (0.5, -0.5, 1.0, -1.0, 0.3), 0.05)
            seen.append((obs, cmd.target_position_m, cmd.grasp_yaw_rad, cmd.gripper_open))
        assert all(s == seen[0] for s in seen)
        assert len(seen[0][0]) == FREE_SIZE and np.all(np.abs(seen[0][0]) <= 1)


def test_zero_action_holds_target_and_lead_is_capped():
    c = make_controller(config())
    st = state()
    c.update(st, (0, 0, 0, 0, 0), 0.05)
    start = c.target
    sagged = replace(st, eef_position_m=(0.25, 0.0, 0.042))
    for _ in range(20):
        c.update(sagged, (0, 0, 0, 0, 0), 0.05)
    assert c.target == pytest.approx(start)                   # 팔이 처져도 목표는 떠밀리지 않는다
    for _ in range(20):
        c.update(sagged, (1, 0, 1, 0, 0), 0.05)
    assert c.target[0] - 0.25 == pytest.approx(0.01) and c.target[2] - 0.042 == pytest.approx(0.015)


def test_losing_the_cube_does_not_end_the_trial():
    c = make_controller(config())
    c.update(state(grasped=True, gripper_open=False, lifted=True), (0, 0, 0, -1, 0), 0.05)
    cmd, _ = c.update(state(gripper_open=False), (0, 0, 0, 1, 0), 0.05)
    assert not cmd.done and cmd.gripper_open


def test_old_contract_keeps_phase_controller():
    assert type(make_controller(full_config(gripper='policy_all'))) is FullController

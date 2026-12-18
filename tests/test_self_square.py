"""self_square: 손목 기준만 바뀌고, 설정이 없으면 기존 동작 그대로다. 시연은 큐브를 밀지 않는다."""
import copy
import math

import numpy as np
import pytest

from learning.full_env import FullEnv, full_config
from learning.full_expert import ExpertPolicy
from robot.control import Phase
from robot.full_control import FullController


def config(square):
    cfg = copy.deepcopy(full_config(gripper='policy_all'))
    if square:
        cfg['control']['full']['self_square'] = True
        cfg['control'].update(demo_side_m=0.008, gripper_open_rad=0.63)
        cfg['model']['initial_qpos'][5] = 0.63
        cfg['model']['ik']['fixed_joint_pitch_rad'] = 0.96
        cfg['model']['real_servo'] = dict(kp_range=[100, 100], max_target_step_m=0.06, policy_target_lead_m=0.025,
                                          z_sag_gain=0.05, z_sag_limit_m=0.035)
    return cfg


def test_default_is_unchanged():
    assert not FullController(config(False)).self_square


@pytest.mark.parametrize('yaw_deg', [0, 20, -30])
def test_demo_grasps_turned_cube_without_pushing(yaw_deg):
    env = FullEnv(config=config(True))
    try:
        obs, info = env.reset(seed=3, options={'placement': dict(x_m=0.30, y_m=0.0, yaw_rad=math.radians(yaw_deg))})
        expert, start, push, done = ExpertPolicy(env), env._cube_pose().center[:2].copy(), 0.0, False
        while not done:
            approaching = env.controller.phase == Phase.APPROACH
            obs, _, terminated, truncated, info = env.step(expert.predict(obs)[0])
            done = terminated or truncated
            if approaching:
                push = max(push, float(np.linalg.norm(env._cube_pose().center[:2] - start)))
        assert info['success'], info['termination_reason']
        assert push < 0.01
    finally:
        env.close()

"""시작 자세 랜덤화: 설정이 있을 때만 바뀌고, 큐브 배치는 그대로다."""
import copy

import numpy as np
import pytest

from learning.full_env import FullEnv, full_config

RANGES = {'x_m': [0.17, 0.32], 'y_m': [-0.08, 0.08], 'z_m': [0.03, 0.09], 'roll_rad': [-0.5, 0.5], 'cube_clearance_m': 0.06}


def make(ranges):
    cfg = copy.deepcopy(full_config(gripper='policy_all'))
    cfg['model']['ik']['fixed_joint_pitch_rad'] = 0.56
    if ranges:
        cfg['model']['start_center_range'] = ranges
    return FullEnv(config=cfg)


def test_random_start_moves_arm_but_not_cube():
    plain, rand = make(None), make(RANGES)
    try:
        starts = []
        for seed in range(12):
            plain.reset(seed=seed)
            rand.reset(seed=seed)
            assert rand.initial_placement == plain.initial_placement
            assert rand._cube_pose().center == pytest.approx(plain._cube_pose().center, abs=1e-6)
            starts.append(rand._grasp_center())
            assert not any(rand._measured[k] for k in ('grasped',))
        starts = np.array(starts)
        assert np.all(np.ptp(starts, axis=0) > [0.05, 0.05, 0.02])
        for i, key in enumerate(('x_m', 'y_m', 'z_m')):
            assert starts[:, i].min() > RANGES[key][0] - 0.005 and starts[:, i].max() < RANGES[key][1] + 0.005
    finally:
        plain.close()
        rand.close()

"""full 정책(#73) 실물 목표가 시뮬과 같은 한 주기 제한을 지키는지 (12/18 실물 손목 90도 점프)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from robot.adapter import Arm, forward_matrix, policy_config, read_yaml
from robot.control import Phase

Q = np.array([.0859, -1.35, 1.35, .6, 1.5, .63])


@pytest.fixture
def arm():
    arm = Arm(policy_config(read_yaml('config.yaml'), 'config.yaml', 'policies/full_n2/policy.zip'))
    arm.configure_policy()
    arm.reset_held()
    return arm


def command(arm, shift, turn):
    frame = forward_matrix(Q[:5])
    centre = frame[:3, 3] + frame[:3, :3] @ arm.offset
    x, y, _ = frame[:3, :3] @ arm.axis
    return SimpleNamespace(target_position_m=tuple(centre + shift), pitch_rad=float(Q[1:4].sum()),
                           grasp_yaw_rad=math.atan2(y, x) + turn, grasp_yaw_period_rad=math.pi,
                           phase=Phase.APPROACH, gripper_open=True)


@pytest.mark.parametrize('turn', [-1.4, -.7, .7, 1.4])
def test_large_turn_is_limited_and_does_not_move_the_tip(arm, turn):
    target = arm.target(command(arm, np.zeros(3), turn), Q)
    assert abs(target.roll - Q[4]) == pytest.approx(arm.cfg['model']['max_joint_delta_rad'], abs=1e-6)
    assert np.linalg.norm(np.array(target.frame_xyz) - forward_matrix(Q[:5])[:3, 3]) < .002


def test_far_target_moves_at_most_one_step(arm):
    target = arm.target(command(arm, np.array([.05, 0, 0]), 0.), Q)
    moved = np.array(target.frame_xyz) - forward_matrix(Q[:5])[:3, 3]
    assert np.linalg.norm(moved) == pytest.approx(arm.cfg['model']['max_eef_step_m'], abs=.002)


def test_small_turn_reaches_requested_heading(arm):
    cmd = command(arm, np.zeros(3), .1)
    q = Q.copy()
    q[4] = arm.target(cmd, Q).roll
    x, y, _ = forward_matrix(q[:5])[:3, :3] @ arm.axis
    assert abs(math.remainder(math.atan2(y, x) - cmd.grasp_yaw_rad, math.pi)) < .002

"""실물: 손목까지 정책이 정하면 측정한 큐브 각도가 그대로 정책에 들어간다 (self_align_grasp가 덮어쓰지 않음)."""
import math

import numpy as np
import pytest

from robot.adapter import Arm, policy_config, read_yaml, solve
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from tests.fake_arm import ROOT


def seen(model, yaw):
    path = ROOT / 'config.yaml'
    cfg = policy_config(read_yaml(path), path, ROOT / model)
    arm = Arm(cfg)
    arm.configure_policy()
    arm.reset_held()
    q = solve(np.array([0., .3, .3, -.04, 1.5]), np.array([.30, 0., .06]), arm.pitch, offset=arm.offset,
              axis=arm.axis, yaw=1.358, yaw_period=math.pi)
    q = np.r_[q, arm.grip_angle(True)]
    cube = dict(x_m=.30, y_m=.01, yaw_rad=yaw, top_face_area_px2=270., capture_stamp_sec=1.)
    return arm, arm.state(forward_matrix(q[:5])[:3, 3], q, cube)


@pytest.mark.parametrize('yaw', [-0.6, -0.2, 0.0, 0.25, 0.7])
def test_five_action_policy_sees_measured_cube(yaw):
    arm, state = seen('policies/xyz5_sac/policy_final.zip', yaw)
    assert arm.real['self_align_grasp'] and arm.controller.yaw_policy
    assert state.cube_yaw_rad == pytest.approx(yaw)
    assert state.cube_position_m[:2] == pytest.approx((.30, .01))


def test_rule_wrist_policy_keeps_self_align():
    _, state = seen('policies/xyz_sac/policy_final.zip', 0.25)
    assert state.cube_yaw_rad == pytest.approx(math.remainder(1.358, math.pi / 2))

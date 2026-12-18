"""실물 입력: 단계 없는 정책이 물고 있는 큐브의 각도와 가림을 바르게 받는다 (12/18)."""
import math

import numpy as np
import pytest

from robot.adapter import Arm, policy_config, read_yaml, solve
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from tests.fake_arm import ROOT

MODEL = 'policies/free_sac_56/policy_final.zip'


def make_arm():
    path = ROOT / 'config.yaml'
    arm = Arm(policy_config(read_yaml(path), path, ROOT / MODEL))
    arm.configure_policy()
    arm.reset_held()
    return arm


def joints(arm, grip):
    q = solve(np.array([0., .3, .3, -.04, 1.5]), np.array([.30, 0., .03]), arm.pitch, offset=arm.offset,
              axis=arm.axis, yaw=math.pi / 2, yaw_period=2 * math.pi)
    return np.r_[q, grip]


def test_held_cube_turns_with_the_gripper_until_seen_again():
    arm = make_arm()
    cube = dict(x_m=.30, y_m=0., yaw_rad=0.6, top_face_area_px2=270., capture_stamp_sec=1.)
    q = joints(arm, arm.grip_angle(True))
    assert arm.state(forward_matrix(q[:5])[:3, 3], q, cube).cube_yaw_rad == pytest.approx(0.6)
    q = joints(arm, 0.275)                                     # 물었다: 집게가 나란히 돌렸다
    state = arm.state(forward_matrix(q[:5])[:3, 3], q, cube)
    assert state.grasped and abs(state.cube_yaw_rad) < 0.02
    q = joints(arm, arm.grip_angle(True))                      # 놓았지만 아직 새 촬영이 없다
    assert abs(arm.state(forward_matrix(q[:5])[:3, 3], q, cube).cube_yaw_rad) < 0.02
    cube = dict(cube, yaw_rad=0.3, capture_stamp_sec=2.)
    assert arm.state(forward_matrix(q[:5])[:3, 3], q, cube).cube_yaw_rad == pytest.approx(0.3)


def test_tilt_and_calibration_match_the_successful_real_runs():
    real = read_yaml(ROOT / 'config.yaml')['real']
    assert real['tool_pitch_rad'] == 0.56
    assert real['gripper_frame_to_grasp_center'] == [-0.0424, -0.0045, -0.0150]

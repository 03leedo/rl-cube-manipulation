"""드라이버: 팔 관절을 같은 비율로 움직여 손이 명령한 쪽으로 간다 (12/18)."""
import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from robot.adapter import solve
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
STEP = dict(zip(NAMES, (.01, .01, .01, .015, .02, .02)))


@pytest.fixture
def step(monkeypatch):
    name = 'ros2_ws.src.week06_ee_control.week06_ee_control.arm_driver'
    for module in ('rclpy', 'rclpy.node', 'sensor_msgs', 'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg',
                   'ament_index_python', 'ament_index_python.packages', 'scservo_sdk'):
        monkeypatch.setitem(sys.modules, module, MagicMock())
    sys.modules['rclpy.node'].Node = object
    monkeypatch.delitem(sys.modules, name, raising=False)
    function = importlib.import_module(name).synchronized_step
    yield function
    sys.modules.pop(name, None)


def test_joint_limits_and_arrival(step):
    out = step(NAMES, [0.] * 6, [0., .5, -.1, .3, .001, .5], STEP)
    assert all(abs(v) <= STEP[n] + 1e-12 for n, v in zip(NAMES, out))
    assert out[1] == pytest.approx(.01) and out[3] / out[1] == pytest.approx(.3 / .5)
    assert out[5] == pytest.approx(.02)                         # 집게는 팔을 기다리지 않는다
    near = [0.001, -.002, 0., .003, 0., .004]
    assert step(NAMES, [0.] * 6, near, STEP) == near


def test_down_command_from_folded_pose_never_raises_the_hand(step):
    q = np.array([.15033, -1.627554, 1.615282, .572175, 1.512505, .63])
    start = forward_matrix(q[:5])[:3, 3]
    for _ in range(6):
        here = forward_matrix(q[:5])[:3, 3]
        goal = np.r_[solve(q[:5], here + [.010, 0, -.010], .56, roll=q[4])[:5], .63]
        for _ in range(5):
            q = np.array(step(NAMES, q, goal, STEP))
    move = forward_matrix(q[:5])[:3, 3] - start
    assert move[2] < 0 and move[0] > .005

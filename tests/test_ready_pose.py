"""Record a stationary pose and reload it through the same checks as the CLI."""
import sys
from types import SimpleNamespace as Msg

import numpy as np
import pytest

from robot import ready, ready_pose
from robot.adapter import Arm, JOINTS, read_yaml
from tests.fake_arm import ROOT


@pytest.fixture
def cfg():
    return read_yaml(ROOT / 'config.yaml')


def message(q, tick):
    return Msg(name=JOINTS[::-1], position=q[::-1],
               header=Msg(stamp=Msg(sec=100, nanosec=tick * 20_000_000)))


def test_record_compare_and_load_without_motor_publishers(cfg, tmp_path, monkeypatch, capsys):
    q = np.array(cfg['real']['ready_joint_positions_rad'])
    q[0] += .01
    q[5] = .618194
    now = [0.]

    class Node:
        def __init__(self, name):
            self.tick = 0

        def create_subscription(self, kind, topic, callback, depth):
            assert topic == '/joint_states'
            self.callback = callback

        def spin(self, timeout_sec):
            self.tick += 1
            now[0] += .02
            self.callback(message(q, self.tick))

        def destroy_node(self):
            pass

    monkeypatch.setitem(sys.modules, 'rclpy', Msg(init=lambda: None, ok=lambda: True,
                                                 spin_once=Node.spin, shutdown=lambda: None))
    monkeypatch.setitem(sys.modules, 'rclpy.node', Msg(Node=Node))
    monkeypatch.setitem(sys.modules, 'sensor_msgs.msg', Msg(JointState=Msg))
    monkeypatch.setattr(ready_pose, 'time', Msg(monotonic=lambda: now[0]))
    path = tmp_path / 'pose.yaml'
    monkeypatch.setattr(sys, 'argv', ['ready_pose', '--seconds', '.1', '--output', str(path)])
    ready_pose.main()
    assert 'shoulder_pan' in capsys.readouterr().out
    recorded = read_yaml(path)
    assert recorded['sample_count'] >= 6
    assert recorded['joint_names'] == JOINTS
    np.testing.assert_allclose(recorded['ready_joint_positions_rad'], q)
    with pytest.raises(FileExistsError):
        ready_pose.save(recorded, path)
    selected = ready.with_recorded_pose(cfg, path)
    np.testing.assert_allclose(Arm(selected).ready_goal(), q)
    assert cfg['real']['ready_joint_positions_rad'][0] != q[0]
    arm = Arm(selected)
    start = Arm(cfg).ready_goal()
    path = ready.plan(arm, start, ready.check_pose(arm, start)[0], .05)
    np.testing.assert_allclose(path[-1][0][:5], q[:5])
    assert path[-1][0][5] == start[5]


@pytest.mark.parametrize('fault', ['bad_names', 'nan', 'limit', 'closed', 'moving',
                                   'replay', 'rx_gap', 'source_gap', 'stale', 'few'])
def test_reject_unusable_record(cfg, fault):
    samples = ready_pose.PoseSamples(cfg)
    q = Arm(cfg).ready_goal()
    samples.add(message(q, 1), .02)
    samples.add(message(q, 2), .04)
    if fault == 'few':
        with pytest.raises(ValueError):
            samples.result(.05)
        return
    msg = message(q.copy(), 3)
    if fault == 'bad_names':
        msg.name[0] = msg.name[1]
    elif fault == 'nan':
        msg.position[1] = np.nan
    elif fault == 'limit':
        msg.position[1] = 20
    elif fault == 'closed':
        msg.position[0] = .31
    elif fault == 'moving':
        msg.position[-1] += 2 * cfg['real']['joint_tolerance_rad']
    elif fault == 'replay':
        msg = message(q, 2)
    elif fault == 'source_gap':
        msg = message(q, 14)
    with pytest.raises(ValueError):
        samples.add(msg, .32 if fault == 'rx_gap' else .06)
        samples.result(.33 if fault == 'stale' else .07)


def test_pose_file_cannot_override_limits_or_swap_joints(cfg, tmp_path):
    q = Arm(cfg).ready_goal().tolist()
    for n, (names, angles) in enumerate(((JOINTS[::-1], q), (JOINTS, q[:5] + [.25]),
                                         (JOINTS, [10.] + q[1:]))):
        path = tmp_path / f'bad{n}.yaml'
        ready_pose.save(dict(joint_names=names, ready_joint_positions_rad=angles,
                             gripper_open_rad=.01), path)
        with pytest.raises(ValueError):
            ready.with_recorded_pose(cfg, path)

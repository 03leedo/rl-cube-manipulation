"""Exercise the real PC and IK callbacks on an in-process ROS-shaped bus."""
from collections import defaultdict
import importlib
import json
import sys
from types import SimpleNamespace as Msg
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from robot.adapter import JOINTS, PACKAGE, read_yaml
from robot.runner import run
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from tests.fake_arm import ROOT, VirtualSTS


class Pose:
    def __init__(self):
        self.header = Msg()
        self.pose = Msg(position=Msg(), orientation=Msg(x=0., y=0., z=0., w=0.))


class Joints:
    def __init__(self):
        self.header = Msg()


class TransportTests(unittest.TestCase):
    def exercise(self, real, mode='manual'):
        listeners, messages = defaultdict(list), defaultdict(list)
        services, timers = {}, defaultdict(list)
        emitted = []
        stamp = Msg(sec=7, nanosec=5)
        elapsed_ms = 0

        class Node:
            def __init__(self, name):
                self.name = name

            def create_subscription(self, kind, topic, callback, depth):
                listeners[topic].append(callback)

            def create_publisher(self, kind, topic, depth):
                def publish(message):
                    messages[topic].append(message)
                    for callback in listeners[topic]:
                        callback(message)
                return Msg(publish=publish)

            def create_timer(self, period, callback, **options):
                timers[self.name].append(callback)

            def create_service(self, kind, topic, callback):
                services[topic] = callback

            def declare_parameter(self, key, default):
                return Msg(value=default)

            def count_publishers(self, topic):
                return 1

            def get_clock(self):
                # PC intentionally runs five seconds behind the Jetson.
                ns = (7000 if self.name == 'g15_control' else 12000) * 10**6 + elapsed_ms * 10**6 + 5
                stamp = Msg(sec=ns // 10**9, nanosec=ns % 10**9)
                return Msg(now=lambda: Msg(nanoseconds=ns, to_msg=lambda: stamp))

            def get_logger(self):
                return Msg(info=emitted.append, warning=emitted.append, error=emitted.append)

            def destroy_node(self):
                pass

        q = [0., -.5, .9, .6, 0., .8]
        args = Msg(mode=mode, config=ROOT / 'config.yaml', real=real, record=None,
                   model=ROOT / 'policies/policy_final.zip', prepare_first=mode == 'policy',
                   delta=(.002, 0, 0), roll_delta=0, grip='hold')
        cfg = read_yaml(args.config)
        if mode == 'policy':
            # Only the virtual policy rehearsal uses unmeasured model estimates.
            draft = read_yaml(ROOT / 'config_real_draft.yaml')['real']
            for key in ('gripper_frame_to_grasp_center', 'wrist_yaw_mapping', 'surface_z_m'):
                cfg['real'][key] = draft[key]

        def replay(node, ik):
            nonlocal elapsed_ms
            package = 'ros2_ws.src.week06_ee_control.week06_ee_control.'
            driver = importlib.import_module(package + 'arm_driver').ArmDriver(sim.bus)
            importlib.import_module(package + 'fk_solver').FKSolver()
            step, publish, _ = timers[node.name]
            start = '/g15/start' if args.prepare_first else '/g15/ready/start'
            initial = sim.read_all_positions()
            assert not sim.packets
            listeners['/safety/torque_enable'][0](Msg(data=True))
            driver._control_step()
            assert driver._torque_enabled, emitted
            assert all(r[42] == initial[m] for m, r in sim.reg.items())
            assert not messages['/joint_targets']
            elapsed_ms = 20
            driver._read_and_publish_state()
            result = services[start](None, Msg())
            assert result.success, result.message
            events = []
            ready_ms = None
            for elapsed_ms in range(30, 30000, 10):
                if elapsed_ms % 20 == 0:
                    driver._read_and_publish_state()
                if ready_ms is not None and elapsed_ms == ready_ms + 80:
                    # The first valid cube is only delivered after arrival.
                    packet = dict(seq=1, capture_stamp_sec=12 + elapsed_ms / 1000 - .04,
                                  frame_id='base_link', valid=True, confidence=.9,
                                  x_m=.32852, y_m=-.00235, yaw_rad=-.13271)
                    listeners['/g15/cube_observation'][0](Msg(data=json.dumps(packet)))
                if elapsed_ms % 50 == 0:
                    step()
                if elapsed_ms % 40 == 0:
                    publish()
                if elapsed_ms % 20 == 0:
                    ik._tick()
                driver._control_step()
                sim.follow()
                for msg in messages['/g15/status'][len(events):]:
                    event = json.loads(msg.data)
                    events.append(event)
                    if event['event'] == 'ready_reached':
                        ready_ms = elapsed_ms
                if ready_ms is None or elapsed_ms <= ready_ms:
                    assert sim.reg[6][42] == initial[6]  # no extra gripper motion
                if events[-1]['event'] == 'finished' or (
                        events[-1]['event'] == 'published' and events[-2]['event'] == 'step'):
                    break
            assert events[0]['points'] == 151
            assert len(messages['/joint_targets']) >= 151, (events[-3:], emitted[-3:])
            assert all(json.loads(m.data)['ok'] for m in messages['/g15/ik_status'])
            assert not messages['/safety/torque_enable']
            if args.prepare_first:
                assert ready_ms and elapsed_ms >= ready_ms + 80, events[-3:]
                assert [e['event'] for e in events if e['event'] != 'published'][-3:] == [
                    'ready_reached', 'policy_started', 'step'], events[-3:]
                action = next(e for e in events if e['event'] == 'step')
                assert action['phase'] == 'APPROACH' and np.linalg.norm(action['action_xy']) > 0
                assert events[-1]['event'] == 'published'
                assert messages['/joint_targets'][-1].position[5] == .63
                assert sim.reg[6][42] == sim.bus.rad_to_tick('gripper', .63)
                assert driver._target == messages['/joint_targets'][-1].position
            else:
                assert not listeners['/g15/cube_observation']
                assert events[-1]['reason'] == 'ready_reached' and events[-1]['success'], events[-1]
                np.testing.assert_allclose(sim.bus.read_positions()[:5],
                                           cfg['real']['ready_joint_positions_rad'][:5], atol=.01)
            listeners['/safety/torque_enable'][0](Msg(data=False))
            driver._control_step()
            assert all(r[40] == 0 for r in sim.reg.values())

        def spin(node):
            module = importlib.import_module(
                'ros2_ws.src.week06_ee_control.week06_ee_control.ik_solver')
            ik = module.IKSolver()
            if mode != 'manual':
                with patch('time.monotonic', side_effect=lambda: elapsed_ms / 1000):
                    return replay(node, ik)
            mkpub = lambda topic: node.create_publisher(None, topic, 10)
            joints = Joints()
            joints.header.stamp, joints.name, joints.position = stamp, JOINTS, q
            pose = Pose()
            pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = forward_matrix(q)[:3, 3]
            mkpub('/ee_pose').publish(pose)
            mkpub('/joint_states').publish(joints)
            # No camera or ready pose is required for a bounded manual jog.
            step, publish, monitor = timers[node.name]
            publish()
            self.assertFalse(messages['/target_pose'])
            self.assertTrue(services['/g15/start'](None, Msg()).success)
            mkpub('/g15/cube_observation').publish(Msg(data='{"valid": false}'))
            step()
            publish()
            monitor()
            if real:
                # A different wrist arriving before the solver tick cannot be
                # combined with a previously committed pose and gripper.
                ik._on_wrist(Msg(data=.5))
                ik._tick()
                self.assertFalse(messages['/joint_targets'])
                ik._on_wrist(Msg(data=0.))
                ik._tick()
                target, = messages['/joint_targets']
                self.assertEqual(target.name, JOINTS)
                self.assertEqual(len(target.position), 6)
                self.assertAlmostEqual(target.position[-1], .8)
                self.assertTrue(json.loads(messages['/g15/ik_status'][-1].data)['ok'])
                ik._tick()
                self.assertEqual(len(messages['/joint_targets']), 1)
            else:
                self.assertTrue(any(json.loads(m.data)['event'] == 'planned' for m in messages['/g15/status']))
                for topic in ('/target_pose', '/gripper_open', '/g15/wrist_roll_target',
                              '/g15/command_cycle', '/joint_targets', '/safety/torque_enable'):
                    self.assertFalse(messages[topic], topic)
            self.assertTrue(services['/g15/stop'](None, Msg()).success)
            count = len(messages['/target_pose'])
            publish()
            self.assertEqual(len(messages['/target_pose']), count)

        modules = {
            'rclpy': Msg(init=lambda: None, ok=lambda: True, spin=spin, shutdown=lambda: None),
            'rclpy.node': Msg(Node=Node),
            'rclpy.clock': Msg(Clock=Msg, ClockType=Msg(STEADY_TIME=1)),
            'geometry_msgs.msg': Msg(PoseStamped=Pose), 'sensor_msgs.msg': Msg(JointState=Joints),
            'std_msgs.msg': Msg(Bool=Msg, Float32=Msg, String=Msg), 'std_srvs.srv': Msg(Trigger=Msg),
            'ament_index_python.packages': Msg(get_package_share_directory=lambda name: str(PACKAGE)),
        }
        with pytest.MonkeyPatch.context() as monkeypatch:
            if mode != 'manual':
                sim = VirtualSTS(monkeypatch)
            # Restore ROS imports only. Unloading SAC's native dependencies
            # (notably cv2) after a run breaks subsequent tests in this process.
            for name, module in modules.items():
                monkeypatch.setitem(sys.modules, name, module)
            package = importlib.import_module('ros2_ws.src.week06_ee_control.week06_ee_control')
            nodes = ('arm_driver', 'fk_solver', 'ik_solver')
            for node in nodes:
                monkeypatch.delitem(sys.modules, f'{package.__name__}.{node}', raising=False)
                monkeypatch.delattr(package, node, raising=False)
            try:
                with patch('robot.runner.read_yaml', return_value=cfg):
                    run(args)
            finally:
                for node in nodes:
                    sys.modules.pop(f'{package.__name__}.{node}', None)
                    vars(package).pop(node, None)

    def test_dry_run_has_no_motor_publishers(self):
        self.exercise(False)

    def test_real_transport_joins_cycle_and_publishes_six_joints(self):
        self.exercise(True)

    def test_logged_pose_to_ready_without_vision(self):
        self.exercise(True, mode='ready')

    def test_logged_pose_through_ready_to_deployed_sac(self):
        self.exercise(True, mode='policy')

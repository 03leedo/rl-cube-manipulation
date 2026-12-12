"""Exercise the real PC and IK callbacks on an in-process ROS-shaped bus."""
from collections import defaultdict
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Msg
import unittest
from unittest.mock import patch

from robot.adapter import JOINTS, PACKAGE, read_yaml
from robot.runner import run
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix


class Pose:
    def __init__(self):
        self.header = Msg()
        self.pose = Msg(position=Msg(), orientation=Msg(x=0., y=0., z=0., w=0.))


class Joints:
    def __init__(self):
        self.header = Msg()


class TransportTests(unittest.TestCase):
    def exercise(self, real):
        listeners, messages = defaultdict(list), defaultdict(list)
        services, timers = {}, defaultdict(list)
        emitted = []
        stamp = Msg(sec=7, nanosec=5)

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

            def get_clock(self):
                return Msg(now=lambda: Msg(nanoseconds=7000000005, to_msg=lambda: stamp))

            def get_logger(self):
                return Msg(info=emitted.append)

            def destroy_node(self):
                pass

        q = [0., -.5, .9, .6, 0., .8]
        cfg = read_yaml(Path(__file__).resolve().parents[1] / 'config.yaml')
        cfg['real'].update(ready_joint_positions_rad=q, observation_timeout_s=1,
                           joint_tolerance_rad=.01, manual_step_limit_m=.005)
        cfg['control']['gripper_open_rad'] = .8
        args = Msg(mode='manual', config='config.yaml', real=real, record=None,
                   delta=(.002, 0, 0), roll_delta=0, grip='hold')

        def spin(node):
            module = importlib.import_module(
                'ros2_ws.src.week06_ee_control.week06_ee_control.ik_solver')
            ik = module.IKSolver()
            mkpub = lambda topic: node.create_publisher(None, topic, 10)
            joints = Joints()
            joints.header.stamp, joints.name, joints.position = stamp, JOINTS, q
            pose = Pose()
            pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = forward_matrix(q)[:3, 3]
            mkpub('/ee_pose').publish(pose)
            mkpub('/joint_states').publish(joints)
            cube = dict(seq=1, capture_stamp_sec=3., valid=True, frame_id='base_link',
                        x_m=.3, y_m=0., yaw_rad=0., confidence=.9)
            # 촬영 시각(3 s)이 PC ROS 시각(7 s)보다 4 s 늦어도 받는다. 나이는 PC 수신 기준이다 (#58).
            mkpub('/g15/cube_observation').publish(Msg(data=json.dumps(cube)))
            timers[node.name][2]()                                   # monitor: 받은 표본 보고
            self.assertIn('cube', json.loads(messages['/g15/status'][-1].data)['samples'])
            cube.update(seq=2, capture_stamp_sec=7.)
            mkpub('/g15/cube_observation').publish(Msg(data=json.dumps(cube)))
            step, publish, monitor = timers[node.name]
            publish()
            self.assertFalse(messages['/target_pose'])
            self.assertTrue(services['/g15/start'](None, Msg()).success)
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
        with patch.dict(sys.modules, modules), patch('robot.runner.read_yaml', return_value=cfg):
            run(args)

    def test_dry_run_has_no_motor_publishers(self):
        self.exercise(False)

    def test_real_transport_joins_cycle_and_publishes_six_joints(self):
        self.exercise(True)

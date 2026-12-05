"""Week 6 /target_pose -> six-joint target with cycle-coherent wrist and grip."""
import json
import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32, String
import yaml

from .cartesian import check_workspace, solve, vector
from .kinematics import LOWER, NAMES, TICK_RAD, UPPER

TARGET_TIMEOUT_SEC = 0.25


class IKSolver(Node):
    def __init__(self):
        super().__init__('ik_solver')
        path = Path(get_package_share_directory('week06_ee_control')) / 'config/joints.yaml'
        self.config = yaml.safe_load(path.read_text(encoding='utf-8'))
        self.inputs = {}
        self.commits = None
        self.last_stamp = -1
        self.solution = None
        self.previous = None
        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        self.create_subscription(PoseStamped, '/target_pose', self._on_target_pose, 10)
        self.create_subscription(Bool, '/gripper_open', self._on_gripper, 10)
        self.create_subscription(Float32, '/g15/wrist_roll_target', self._on_wrist, 10)
        self.create_subscription(String, '/g15/command_cycle', self._on_cycle, 10)
        self._publisher = self.create_publisher(JointState, '/joint_targets', 10)
        self.feedback = self.create_publisher(String, '/g15/ik_status', 10)
        self.create_timer(1 / 60, self._tick)

    def _save(self, key, value):
        self.inputs[key] = (value, time.monotonic())

    def _on_joint_state(self, msg):
        try:
            joints = dict(zip(msg.name, msg.position))
            self._save('joints', vector([joints[n] for n in NAMES], 5, 'joints'))
        except (ValueError, KeyError):
            self.inputs.pop('joints', None)

    def _on_target_pose(self, msg):
        self._save('pose', msg)

    def _on_gripper(self, msg):
        self._save('grip', msg.data)

    def _on_wrist(self, msg):
        self._save('roll', msg.data)

    def _on_cycle(self, msg):
        try:
            spec = json.loads(msg.data)
            stamp = spec['stamp_ns']
            if type(stamp) is not int or stamp <= self.last_stamp:
                return
            if type(spec['open']) is not bool:
                raise ValueError('invalid gripper state')
            self.commits = (spec, time.monotonic())
        except (KeyError, TypeError, ValueError):
            self.commits = None

    def _tick(self):
        if self.commits is None:
            return
        cycle, received = self.commits
        now = time.monotonic()
        if now - received > TARGET_TIMEOUT_SEC:
            self.commits = None
            return
        keys = ('joints', 'pose', 'grip', 'roll')
        if any(k not in self.inputs or now - self.inputs[k][1] > TARGET_TIMEOUT_SEC for k in keys):
            return
        joints, pose, opened, roll = (self.inputs[k][0] for k in keys)
        stamp = pose.header.stamp.sec * 10**9 + pose.header.stamp.nanosec
        # Scalar ROS messages have no header. Only commit the exact requested
        # values together with their matching stamped pose, regardless of DDS order.
        if stamp != cycle['stamp_ns'] or opened != cycle['open'] or roll != cycle.get('roll'):
            return
        self.commits = None
        self.last_stamp = stamp
        result = {'stamp_ns': stamp, 'ok': False}
        try:
            p, o = pose.pose.position, pose.pose.orientation
            if pose.header.frame_id != 'base_link' or not (
                o.x == o.z == 0 and abs(math.hypot(o.y, o.w) - 1) < 1e-5
            ):
                raise ValueError('expected normalized base_link pitch quaternion')
            pitch = 2 * math.atan2(o.y, o.w)
            xyz = (p.x, p.y, p.z)
            check_workspace(xyz, pitch, self.config['pose_range_limit'])
            grip = float(cycle['gripper_rad'])
            lo, hi = self.config['limit_rad']['gripper']
            if not lo <= grip <= hi:
                raise ValueError('gripper outside limits')
            key = (*xyz, pitch, roll)
            if key != self.previous:
                self.solution = solve(joints, xyz, pitch, roll=roll)
                self.previous = key
            ticks = np.clip(np.rint(self.solution / TICK_RAD), np.ceil(LOWER / TICK_RAD), np.floor(UPPER / TICK_RAD))
            if time.monotonic() - min(received, *(self.inputs[k][1] for k in keys)) > TARGET_TIMEOUT_SEC:
                raise ValueError('IK inputs expired during solve')
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = NAMES + ['gripper']
            msg.position = (ticks * TICK_RAD).tolist() + [grip]
            self._publisher.publish(msg)
            result['ok'] = True
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
            self.previous = self.solution = None
            result['reason'] = str(exc)
        self.feedback.publish(String(data=json.dumps(result)))


def main(args=None):
    rclpy.init(args=args)
    node = IKSolver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

"""Read-only G15 ready-pose recorder. Uses /joint_states and never creates a motor publisher."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import yaml

from robot.adapter import Arm, JOINTS, positive, read_yaml
from robot.ready import check_pose


class PoseSamples:
    """Collect consecutive, stationary, open-gripper feedback in canonical joint order."""

    def __init__(self, config):
        self.arm = Arm(config)
        real = config['real']
        self.gap = positive(real.get('feedback_timeout_s', real['observation_timeout_s']),
                            'feedback_timeout_s')
        self.tolerance = positive(real['joint_tolerance_rad'], 'joint_tolerance_rad')
        self.samples = []
        self.first_rx = self.last_rx = self.last_stamp = None

    def add(self, msg, now):
        if (len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name)
                or set(msg.name) != set(JOINTS)):
            raise ValueError('expected six unique G15 joints')
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if self.last_stamp is not None:
            if stamp <= self.last_stamp:
                raise ValueError('duplicate or out-of-order joint sample')
            if now - self.last_rx > self.gap or stamp - self.last_stamp > self.gap * 1e9:
                raise ValueError('interrupted joint feedback')
        values = dict(zip(msg.name, msg.position))
        q = self.arm.feedback([values[k] for k in JOINTS])
        self.arm.require_open(q[5])
        check_pose(self.arm, q)
        if self.first_rx is None:
            self.first_rx = now
        self.last_rx, self.last_stamp = now, stamp
        self.samples.append(q)

    def result(self, now):
        if len(self.samples) < 3 or now - self.last_rx > self.gap:
            raise ValueError('insufficient or stale joint samples')
        spread = np.ptp(self.samples, axis=0)
        if max(spread) > self.tolerance:
            axis = JOINTS[int(np.argmax(spread))]
            raise ValueError(f'arm moving: {axis} range {max(spread):.5f} rad')
        q = np.mean(self.samples, axis=0)
        xyz, pitch = check_pose(self.arm, q)
        return dict(joint_names=JOINTS, ready_joint_positions_rad=q.tolist(),
                    sample_count=len(self.samples), duration_s=self.last_rx - self.first_rx,
                    peak_to_peak_rad=spread.tolist(), wrist_xyz_m=xyz.tolist(), pitch_rad=pitch)


def collect(config, seconds):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    seconds = positive(seconds, 'seconds')
    samples = PoseSamples(config)
    topic = config['real']['joint_states_topic']
    rclpy.init()
    node = Node('g15_ready_pose')
    try:
        node.create_subscription(JointState, topic, lambda msg: samples.add(msg, time.monotonic()), 1)
        deadline = time.monotonic() + 5.
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            now = time.monotonic()
            if samples.first_rx is None:
                if now >= deadline:
                    raise ValueError(f'no feedback on {topic}')
            elif now - samples.last_rx > samples.gap:
                raise ValueError('stale joint feedback')
            elif samples.last_rx - samples.first_rx >= seconds:
                return samples.result(now)
        raise ValueError('measurement interrupted')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def save(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        yaml.safe_dump(record, output, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--seconds', type=float, default=1.)
    parser.add_argument('--output', type=Path, help='새 준비 자세 YAML 경로. 생략하면 화면에만 표시')
    args = parser.parse_args()
    try:
        config = read_yaml(args.config)
        record = collect(config, args.seconds)
        q = record['ready_joint_positions_rad']
        pitch = record['pitch_rad']
        print(f"정지 표본 {record['sample_count']}개, 손목 XYZ (m) {record['wrist_xyz_m']}")
        print(f"기울기 {pitch:.4f} rad ({math.degrees(pitch):.1f}°)")
        print('ready_joint_positions_rad: ' + str(q))
        arm = Arm(config)
        if arm.real.get('ready_joint_positions_rad') is not None:
            for name, diff in zip(JOINTS[:5], q[:5] - arm.ready_goal()[:5]):
                print(f'{name} 설정 대비 {diff:+.5f} rad')
            try:
                arm.ready(q)
                print('현재 설정의 준비 자세 허용 범위 안')
            except ValueError as exc:
                print(f'현재 설정과 차이가 있음 ({exc})')
        if args.output:
            save(record, args.output)
            print(f'준비 자세 후보 저장 완료 {args.output}')
    except (ImportError, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f'준비 자세 기록 실패: {exc}\n')


if __name__ == '__main__':
    main()

"""비전(YOLO) 없이 정책을 먼저 시험하기 위한 '대역' 큐브 관측 발행기.

자로 잰 큐브 위치를 /g15/cube_observation 형식(JSON String)으로 계속 발행한다.
실습 PC에서 실행하므로 PC·Jetson 시계 동기화가 필요 없다.

  --mode fixed   (기본) 항상 같은 위치·작업면 높이를 보낸다.
                 APPROACH → ALIGN_DESCEND → CLOSE까지 시험할 수 있다.
                 들림을 볼 수 없으므로 LIFT에서 멈춘다(시간 초과).
  --mode follow  그리퍼가 '잡음' 각도 범위로 닫히면 큐브가 잡는 중심을 따라간다고 가정한다.
                 열리면 그 자리 작업면에 놓인 것으로 본다. 집기 → 들기 → 운반 → 놓기 전체 흐름을
                 시험할 수 있다. 단, 실제 큐브를 보지 않으므로 미끄러지거나 떨어져도 성공으로 보일 수 있다.
                 반드시 눈으로 확인하고, 최종 결과·보고서 수치에는 쓰지 않는다.

실행 (실습 PC · Ubuntu, 1.5절 환경. 저장소 루트에서):
  python3 records/stand_in_cube.py --xy-m 0.300 0.000 --yaw-deg 0 --mode follow
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 저장소 루트에서 바로 실행

from learning.env import load_config
from robot.adapter import JOINTS
from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import heading
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix


class StandInCube:
    """관절값만으로 큐브 상태를 흉내 낸다 (ROS 없이 시험 가능)."""

    def __init__(self, config, xy, yaw, follow):
        real, task = config['real'], config['task']
        self.surface = float(real['surface_z_m'])
        self.half = float(task['cube_size_m']) / 2
        self.offset = np.asarray(real['gripper_frame_to_grasp_center'], dtype=float)
        self.axis = np.asarray(real['wrist_yaw_mapping'], dtype=float)
        self.grasp = tuple(real['grasp_gripper_range_rad'])
        self.tolerance = float(real['grasp_xy_tolerance_m'])
        self.follow = follow
        self.xy = np.asarray(xy, dtype=float)
        self.yaw = float(yaw)
        self.bottom = self.surface
        self.held = None          # 잡은 순간의 (큐브 yaw - jaw yaw)

    def update(self, q):
        if not self.follow:
            return
        frame = forward_matrix(np.asarray(q[:5], dtype=float))
        centre = frame[:3, 3] + frame[:3, :3] @ self.offset
        jaw = heading(frame[:3, :3], self.axis)
        closed_on_cube = self.grasp[0] <= q[5] <= self.grasp[1]
        if self.held is None and closed_on_cube and math.dist(centre[:2], self.xy) <= self.tolerance:
            self.held = self.yaw - jaw
        elif self.held is not None and not closed_on_cube:
            self.held = None
            self.bottom = self.surface                     # 놓으면 그 자리 작업면에 선다
        if self.held is not None:
            self.xy = centre[:2].copy()
            self.bottom = max(self.surface, centre[2] - self.half)
            self.yaw = math.remainder(jaw + self.held, 2 * math.pi)

    def packet(self, seq, stamp, session):
        return {'valid': True, 'frame_id': 'base_link', 'seq': seq, 'capture_stamp_sec': stamp,
                'session_id': session, 'x_m': float(self.xy[0]), 'y_m': float(self.xy[1]),
                'yaw_rad': self.yaw, 'confidence': 1.0, 'bottom_z_m': float(self.bottom),
                'source': 'stand_in_' + ('follow' if self.follow else 'fixed')}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--xy-m', type=float, nargs=2, required=True, help='자로 잰 큐브 중심 (base_link, m)')
    parser.add_argument('--yaw-deg', type=float, default=0.0)
    parser.add_argument('--mode', choices=['fixed', 'follow'], default='fixed')
    parser.add_argument('--rate-hz', type=float, default=10.0)
    args = parser.parse_args()

    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    config = load_config(args.config)
    cube = StandInCube(config, args.xy_m, math.radians(args.yaw_deg), args.mode == 'follow')
    rclpy.init()
    node = rclpy.create_node('g15_stand_in_cube')
    pub = node.create_publisher(String, config['vision']['observation_topic'], 1)
    session, seq = f'stand-in-{os.getpid()}', [0]

    def joints(msg):
        values = dict(zip(msg.name, msg.position))
        if all(name in values for name in JOINTS):
            cube.update([values[name] for name in JOINTS])

    def tick():
        now = node.get_clock().now().nanoseconds * 1e-9
        pub.publish(String(data=json.dumps(cube.packet(seq[0], now, session))))
        seq[0] += 1

    node.create_subscription(JointState, config['real']['joint_states_topic'], joints, 1)
    node.create_timer(1.0 / args.rate_hz, tick)
    node.get_logger().warn(f'대역 큐브 관측 발행 중 ({args.mode}). 실제 비전이 아니므로 결과는 눈으로 확인할 것')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

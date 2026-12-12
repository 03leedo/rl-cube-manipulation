"""준비 자세로 천천히 돌아가기 (#60). 회차 사이에 팔을 ready_joint_positions_rad로 되돌린다.

사용 (실습 PC의 WSL, 저장소 루트). 정책 실행 중이면 먼저 멈춘다(/g15/stop). 토크가 켜져 있어야 한다.
  python3 -m robot.go_ready --config config.yaml                    # 그리퍼는 지금 각도 유지
  python3 -m robot.go_ready --config config.yaml --gripper open     # 그리퍼도 열기 (close·ready 가능)
  python3 -m robot.go_ready --config config.yaml --speed 0.2        # 더 천천히 (rad/s)

드라이버 /joint_targets에 6개 관절 목표를 직접 보낸다. IK 노드는 정책 실행기의 명령 주기가 있을 때만
/joint_targets를 내보내므로, 정책이 멈춰 있으면 둘이 겹치지 않는다. 드라이버도 관절별 속도 제한을 건다.
"""
import argparse

import numpy as np

from robot.adapter import JOINTS, Arm, read_yaml, vector

STALE_S = 0.2          # /joint_states가 이보다 오래 끊기면 멈춘다
DIVERGE_RAD = 0.3      # 명령과 실제 팔 관절이 이보다 벌어지면 걸림·충돌로 보고 멈춘다
TOLERANCE_RAD = 0.02   # 팔 관절 5개가 이 안이면 도착 (정책 시작 허용 ready_tolerance_rad보다 작게)


def next_command(command, target, max_step):
    """모든 관절이 함께 도착하도록, 가장 먼 관절이 max_step만 움직이게 비율을 맞춘 다음 명령."""
    command = np.asarray(command, dtype=np.float64)
    remaining = np.asarray(target, dtype=np.float64) - command
    largest = float(np.max(np.abs(remaining)))
    if largest <= max_step:
        return command + remaining
    return command + remaining * (max_step / largest)


class GoReady:
    """측정값을 받아 다음 관절 명령과 상태를 돌려준다. 상태: moving / reached / stale_joint_states /
    diverged / timeout. moving이 아니면 끝이며, 실패면 명령은 현재 측정값(그 자리 유지)이다."""

    def __init__(self, config, speed_rad_s=0.3, gripper='keep', timeout_s=20.0, period=0.04):
        if gripper not in ('keep', 'open', 'close', 'ready'):
            raise ValueError('gripper must be keep, open, close or ready')
        if not 0 < speed_rad_s <= 1.0:
            raise ValueError('speed must be in (0, 1] rad/s')
        self.arm = Arm(config)
        self.ready = vector(config['real']['ready_joint_positions_rad'], 6, 'ready_joint_positions_rad')
        for name, angle in zip(JOINTS, self.ready):
            self.arm.limit(name, angle)
        self.speed, self.gripper, self.timeout, self.period = speed_rad_s, gripper, timeout_s, period
        self.tolerance = TOLERANCE_RAD
        self.command = self.target = self.started = None

    def target_for(self, measured):
        target = self.ready.copy()
        if self.gripper == 'keep':
            target[5] = float(measured[5])
        elif self.gripper in ('open', 'close'):
            target[5] = self.arm.grip_angle(self.gripper == 'open')
        return target

    def step(self, measured, measured_time, now):
        measured = np.asarray(measured, dtype=np.float64)
        if self.command is None:
            self.command, self.target, self.started = measured.copy(), self.target_for(measured), now
        if now - measured_time > STALE_S:
            return measured, 'stale_joint_states'
        if np.max(np.abs(measured[:5] - self.command[:5])) > DIVERGE_RAD:
            return measured, 'diverged'
        if (np.allclose(self.command, self.target)
                and np.max(np.abs(measured[:5] - self.target[:5])) <= self.tolerance):
            return self.target.copy(), 'reached'
        if now - self.started > self.timeout:
            return measured, 'timeout'
        self.command = next_command(self.command, self.target, self.speed * self.period)
        return self.command.copy(), 'moving'

    def report(self, measured):
        target = self.target if self.target is not None else self.ready
        return ', '.join(f'{name} {m - t:+.3f}' for name, m, t in zip(JOINTS[:5], measured[:5], target[:5]))


HINTS = {
    'stale_joint_states': '/joint_states가 끊겼다. 드라이버가 켜져 있는지 확인한다.',
    'diverged': '팔이 명령을 따라오지 않는다. 토크가 켜져 있는지, 무언가에 걸렸는지 확인한다.',
    'timeout': '시간 안에 도착하지 못했다. 남은 차이를 보고 다시 실행하거나 손으로 맞춘다.',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--speed', type=float, default=0.3, help='최대 관절 속도 rad/s (기본 0.3)')
    parser.add_argument('--gripper', choices=['keep', 'open', 'close', 'ready'], default='keep')
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()
    config = read_yaml(args.config)
    mover = GoReady(config, args.speed, args.gripper, args.timeout)

    import time
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node('g15_go_ready')
    latest = {}
    result = {}

    def on_joints(msg):
        values = dict(zip(msg.name, msg.position))
        if all(name in values for name in JOINTS):
            latest['q'] = (np.array([values[name] for name in JOINTS]), time.monotonic())

    publisher = node.create_publisher(JointState, '/joint_targets', 10)
    node.create_subscription(JointState, config['real']['joint_states_topic'], on_joints, 10)

    def send(command):
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = [float(v) for v in command]
        publisher.publish(msg)

    def tick():
        if 'q' not in latest or result:
            return
        measured, stamp = latest['q']
        command, status = mover.step(measured, stamp, time.monotonic())
        send(command)
        if status != 'moving':
            result.update(status=status, measured=measured)

    node.create_timer(mover.period, tick)
    print(f'준비 자세로 이동: 최대 {args.speed} rad/s, 그리퍼 {args.gripper}. 정책 실행기는 멈춰 있어야 한다.')
    try:
        deadline = time.monotonic() + args.timeout + 5
        while rclpy.ok() and not result and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not result:
            raise SystemExit(f'{config["real"]["joint_states_topic"]}에서 관절값을 받지 못했다.')
    finally:
        node.destroy_node()
        rclpy.shutdown()
    status = result['status']
    print(f'결과: {status}  (남은 차이 rad: {mover.report(result["measured"])})')
    if status != 'reached':
        raise SystemExit(HINTS[status])


if __name__ == '__main__':
    main()

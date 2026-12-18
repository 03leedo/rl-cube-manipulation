#!/usr/bin/env python3
"""Read arm joints, accept IK targets, and drive the physical servos."""

import json
import math
import time
from typing import List, Optional

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from .hardware_interface import FeetechBus, TorqueOffError, load_joint_config


JOINT_STATES_TOPIC = "/joint_states"
JOINT_TARGETS_TOPIC = "/joint_targets"
TORQUE_TOPIC = "/safety/torque_enable"
WRITE_SPEED = 32767
WRITE_ACCELERATION = 50


def synchronized_step(names, commanded, target, maximum):
    """Move every arm joint by the same fraction of its remaining angle.

    Clipping each joint on its own let the wrist finish before the shoulder: from the
    folded ready pose a command 25 mm down raised the hand 65 mm (12/18). No joint
    exceeds its own speed limit. The gripper does not move the hand, so it stays separate.
    """
    errors = [goal - previous for goal, previous in zip(target, commanded)]
    arm = [abs(error) / maximum[name] for name, error in zip(names, errors) if name != "gripper"]
    slowest = max([1.0, *arm])
    result = []
    for name, previous, goal, error in zip(names, commanded, target, errors):
        scale = max(1.0, abs(error) / maximum[name]) if name == "gripper" else slowest
        result.append(goal if scale == 1.0 else previous + error / scale)
    return result


class ArmDriver(Node):
    """Connect ROS 2 joint topics to one Feetech servo bus."""

    def __init__(self, bus: FeetechBus) -> None:
        super().__init__("arm_driver")
        # Refuse legacy one-axis launches instead of silently arming all axes.
        for flag in ("g15_reverse_roll", "g15_wrist_check", "g15_gripper_check"):
            if self.declare_parameter(flag, False).value:
                raise ValueError(f"retired bench test: {flag}")
        self._bus = bus
        self._config = bus.config

        self._torque_requested = False
        self._torque_enabled = False
        self._release_pending = False
        self._last_stamp_ns = None
        self._ignored_target_time = None
        self._commanded: Optional[List[float]] = None
        self._target: Optional[List[float]] = None
        self._last_target_time: Optional[float] = None
        self._last_write_time = 0.0
        self._last_disabled_warning = 0.0

        self._state_publisher = self.create_publisher(
            JointState, JOINT_STATES_TOPIC, 10
        )
        self.create_subscription(
            JointState, JOINT_TARGETS_TOPIC, self._on_target, 1
        )
        self.create_subscription(Bool, TORQUE_TOPIC, self._on_torque, 10)

        self.create_timer(
            1.0 / self._config.publish_hz,
            self._read_and_publish_state,
        )
        self.create_timer(
            1.0 / self._config.control_hz,
            self._control_step,
        )

        if self.declare_parameter("elbow_diagnostics", False).value:
            from std_msgs.msg import String
            self._elbow_pub = self.create_publisher(String, "/g15/elbow_feedback", 10)
            self.create_timer(0.05, self._publish_elbow_feedback)

    def _publish_elbow_feedback(self):
        """Use the driver executor so no other process competes for the serial bus."""
        if not self._elbow_pub.get_subscription_count() or self._release_pending:
            return
        from std_msgs.msg import String
        start = time.monotonic()
        row = dict(stamp_ns=self.get_clock().now().nanoseconds, monotonic_s=start)
        try:
            row.update(self._bus.elbow_feedback())
        except Exception as exc:
            row['read_error'] = str(exc)
        row['read_ms'] = 1000 * (time.monotonic() - start)
        self._elbow_pub.publish(String(data=json.dumps(row)))

    def _clear_targets(self):
        self._torque_requested = self._torque_enabled = False
        self._target = self._commanded = None
        self._last_target_time = self._last_stamp_ns = None

    def _read_and_publish_state(self) -> None:
        """Read measured joints and publish /joint_states."""
        try:
            measured = self._bus.read_positions()
        except Exception as exc:
            self.get_logger().error(f"관절값 읽기 실패: {exc}")
            return

        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self._config.joint_names)
        message.position = list(measured)
        self._state_publisher.publish(message)

    def _on_target(self, message: JointState) -> None:
        """Validate and store one complete IK target."""
        if not message.name or len(message.name) != len(message.position):
            self.get_logger().error("관절 name과 position 개수가 올바르지 않습니다.")
            return
        if len(set(message.name)) != len(message.name):
            self.get_logger().error("중복된 관절 이름이 있습니다.")
            return

        received = {
            name: float(position)
            for name, position in zip(message.name, message.position)
        }
        expected = set(self._config.joint_names)
        if set(received) != expected:
            missing = sorted(expected - set(received))
            unknown = sorted(set(received) - expected)
            self.get_logger().error(
                "5개 arm joint와 gripper 전체 목표가 필요합니다. "
                f"missing={missing}, unknown={unknown}"
            )
            return

        ordered = []
        for name in self._config.joint_names:
            value = received[name]
            lower, upper = self._config.limit_rad[name]
            if not math.isfinite(value) or not lower <= value <= upper:
                self.get_logger().error(
                    f"{name}={value:.4f} rad 목표 거부; "
                    f"허용 범위=[{lower:.4f}, {upper:.4f}] rad"
                )
                return
            ordered.append(value)

        now = time.monotonic()
        if not self._torque_enabled:
            self._ignored_target_time = now
            if now - self._last_disabled_warning >= 2.0:
                self.get_logger().warning(
                    "토크가 꺼져 있어 IK 목표를 실행하지 않습니다."
                )
                self._last_disabled_warning = now
            return

        # The IK publisher stamps on this Jetson. Do not replay queued goals
        # from before this enable, even when a callback runs after arming.
        stamp = message.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        age = self.get_clock().now().nanoseconds - ns
        if ns <= self._last_stamp_ns or not 0 <= age <= self._config.command_timeout_ms * 10**6:
            self.get_logger().warning("Ignoring pre-enable or stale joint target")
            return
        # A publisher already streaming while off may keep re-stamping the
        # previous run. Stay at the sampled pose until that stream has ended.
        if self._ignored_target_time is not None:
            if now - self._ignored_target_time <= self._config.command_timeout_ms / 1000:
                self._ignored_target_time = now
                if now - self._last_disabled_warning >= 2.0:
                    self.get_logger().warning("Holding: stop the pre-enable joint target stream")
                    self._last_disabled_warning = now
                return
            self._ignored_target_time = None
        # The extended shoulder range is for holding and returning from rest only.
        j2 = self._config.joint_names.index("shoulder_lift")
        if ordered[j2] < min(-1.74533, self._commanded[j2]) - 1e-10:
            self.get_logger().error("Rejecting outward shoulder motion in recovery range")
            return
        self._last_stamp_ns = ns
        self._target = ordered
        self._last_target_time = now - age / 1e9

    def _on_torque(self, message: Bool) -> None:
        """Store a torque request; the control timer applies it."""
        if not message.data:
            if self._last_target_time is not None:
                self._ignored_target_time = self._last_target_time
            self._clear_targets()
            self._release_pending = True
        elif not self._release_pending:
            self._torque_requested = True

    def _apply_torque_request(self) -> bool:
        """Only accept movement after the complete hold has been read back."""
        if self._release_pending:
            self._bus.disable_torque()
            self._release_pending = False
            self.get_logger().warning("Servo torque disabled")
            return False
        if self._torque_enabled or not self._torque_requested:
            return self._torque_enabled

        self._clear_targets()
        try:
            held = self._bus.enable_hold()
        except TorqueOffError:
            self._release_pending = True
            raise
        self._last_stamp_ns = self.get_clock().now().nanoseconds
        self._torque_requested = self._torque_enabled = True
        self._target = list(held)
        self._commanded = list(held)
        self._last_write_time = time.monotonic()
        self.get_logger().warning(
            "Servo torque enabled; current pose is the initial hold target"
        )
        return True

    def _log_hold_feedback(self) -> None:
        """Compare the last transmitted ticks to the STS latch once, after motion."""
        try:
            rows = self._bus.inspect_hold()
            for name, angle in zip(self._config.joint_names, self._commanded):
                mode, torque, goal, actual = rows[name]
                sent = self._bus.rad_to_tick(name, angle)
                line = (f"STS hold {name}: mode={mode} torque={torque} "
                        f"sent={sent} goal={goal} actual={actual} error_ticks={goal-actual}")
                if mode != 0 or torque != 1 or goal != sent:
                    self.get_logger().error(line)
                else:
                    self.get_logger().info(line)
        except Exception as exc:
            self.get_logger().error(f"STS hold readback unavailable: {exc}")

    def _control_step(self) -> None:
        """Apply torque requests and move one speed-limited step."""
        try:
            if not self._apply_torque_request():
                return
        except Exception as exc:
            self.get_logger().error(f"토크 요청 처리 실패: {exc}")
            return

        # The STS holds its latched target. Until a fresh post-enable target
        # arrives there is no reason to send an additional position packet.
        if self._last_target_time is None:
            return

        now = time.monotonic()
        age_ms = (now - self._last_target_time) * 1000.0
        if age_ms > self._config.command_timeout_ms:
            # Let the servo hold its last bounded command. Do not re-arm a
            # released servo by continuously replaying a timed-out target.
            self._target = list(self._commanded)
            self._last_target_time = None
            self.get_logger().warning("Joint target timeout: no further targets sent")
            self._log_hold_feedback()
            return

        dt = 1.0 / self._config.control_hz
        next_command = synchronized_step(
            self._config.joint_names, self._commanded, self._target,
            {name: self._config.max_vel_rad_s[name] * dt for name in self._config.joint_names},
        )

        command_changed = any(
            abs(new - old) > 1.0e-9
            for new, old in zip(next_command, self._commanded)
        )
        heartbeat_due = (
            now - self._last_write_time
            >= 1.0 / self._config.heartbeat_hz
        )
        if not command_changed and not heartbeat_due:
            return

        try:
            self._bus.write_positions(
                next_command, WRITE_SPEED, WRITE_ACCELERATION
            )
        except Exception as exc:
            self.get_logger().error(f"관절 목표 쓰기 실패: {exc}")
            return

        self._commanded = next_command
        self._last_write_time = now


def main(args=None) -> None:
    """Run the arm driver with explicit startup and shutdown safety."""
    rclpy.init(args=args)
    config_path = (
        get_package_share_directory("week06_ee_control")
        + "/config/joints.yaml"
    )
    config = load_joint_config(config_path)
    bus = FeetechBus(config)
    node = None

    try:
        bus.disable_torque()
        node = ArmDriver(bus)
        node.get_logger().warning("Servo torque disabled on startup")
        gain = node.declare_parameter("position_p_gain", 0).value
        if gain:
            arm = [name for name in config.joint_names if name != "gripper"]
            node.get_logger().warning(
                f"STS P gain set until power-off: {bus.set_position_p_gain(gain, arm)}"
            )
        rows = bus.inspect_hold()
        for violation in bus.idle_diagnostics(rows):
            node.get_logger().warning(f"Torque OFF, monitoring only: {violation}")
        node.get_logger().info(f"STS (mode, torque, previous goal, actual) {rows}")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            bus.disable_torque()
            if node is not None:
                node.get_logger().warning("Servo torque disabled on shutdown")
        except Exception as exc:
            if node is not None:
                node.get_logger().error(f"종료 중 토크 해제 실패: {exc}")
        if node is not None:
            node.destroy_node()
        bus.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

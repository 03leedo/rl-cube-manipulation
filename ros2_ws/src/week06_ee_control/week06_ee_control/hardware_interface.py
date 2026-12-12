"""Minimal Feetech servo interface used by the week 6 arm driver."""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import yaml


@dataclass
class JointConfig:
    """Joint limits, conversion values, control rates, and bus settings."""

    joint_names: List[str]
    servo_id: Dict[str, int]
    sign: Dict[str, int]
    zero_offset_rad: Dict[str, float]
    limit_rad: Dict[str, Tuple[float, float]]
    max_vel_rad_s: Dict[str, float]
    device: str
    baudrate: int
    publish_hz: float
    control_hz: float
    command_timeout_ms: int
    heartbeat_hz: float
    ticks_per_rev: int
    center_tick: int
    servo_type: str


def load_joint_config(path: str) -> JointConfig:
    """Read joints.yaml and convert each setting to its expected type."""
    with open(path, "r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    names = list(raw["joint_names"])
    feetech = raw.get("feetech") or {}
    servo_type = str(feetech.get("model", "sts")).lower()
    if "sts" in servo_type or "3215" in servo_type:
        servo_type = "sts"

    return JointConfig(
        joint_names=names,
        servo_id={name: int(raw["servo_id"][name]) for name in names},
        sign={name: int((raw.get("sign") or {}).get(name, 1)) for name in names},
        zero_offset_rad={
            name: float((raw.get("zero_offset_rad") or {}).get(name, 0.0))
            for name in names
        },
        limit_rad={
            name: (
                float(raw["limit_rad"][name][0]),
                float(raw["limit_rad"][name][1]),
            )
            for name in names
        },
        max_vel_rad_s={
            name: float(raw["max_vel_rad_s"][name]) for name in names
        },
        device=str(raw.get("device", "/dev/ttyACM0")),
        baudrate=int(raw.get("baudrate", 1000000)),
        publish_hz=float(raw.get("publish_hz", 50.0)),
        control_hz=float(raw.get("control_hz", 100.0)),
        command_timeout_ms=int(raw.get("command_timeout_ms", 300)),
        heartbeat_hz=float(raw.get("heartbeat_hz", 10.0)),
        ticks_per_rev=int(feetech.get("ticks_per_rev", 4096)),
        center_tick=int(feetech.get("center_tick", 2048)),
        servo_type=servo_type,
    )


class FeetechBus:
    """Connect to the servos and convert between radians and encoder ticks."""

    def __init__(self, config: JointConfig) -> None:
        self.config = config
        try:
            from vassar_feetech_servo_sdk import ServoController
        except ImportError as exc:
            raise RuntimeError(
                "vassar_feetech_servo_sdk가 없습니다. "
                "'pip install vassar-feetech-servo-sdk'를 실행하세요."
            ) from exc

        self._controller = ServoController(
            servo_ids=[config.servo_id[name] for name in config.joint_names],
            servo_type=config.servo_type,
            port=config.device,
            baudrate=config.baudrate,
        )
        self._controller.connect()

    def close(self) -> None:
        """Close the serial connection."""
        if self._controller is not None:
            self._controller.disconnect()
            self._controller = None

    def rad_to_tick(self, name: str, radians: float) -> int:
        """Convert a ROS joint angle to a servo encoder tick."""
        shifted = (
            (radians - self.config.zero_offset_rad[name])
            * self.config.sign[name]
        )
        return int(
            round(
                self.config.center_tick
                + shifted
                * self.config.ticks_per_rev
                / (2.0 * math.pi)
            )
        )

    def tick_to_rad(self, name: str, tick: int) -> float:
        """Convert a servo encoder tick to a ROS joint angle."""
        shifted = (
            (tick - self.config.center_tick)
            * (2.0 * math.pi)
            / self.config.ticks_per_rev
        )
        return (
            shifted * self.config.sign[name]
            + self.config.zero_offset_rad[name]
        )

    def read_positions(self) -> List[float]:
        """Read every servo and return radians in configured joint order."""
        ticks = self._controller.read_all_positions()
        positions = []
        for name in self.config.joint_names:
            servo_id = self.config.servo_id[name]
            if servo_id not in ticks:
                raise RuntimeError(f"servo id {servo_id} 응답이 없습니다.")
            positions.append(self.tick_to_rad(name, int(ticks[servo_id])))
        return positions

    def write_positions(
        self,
        positions: List[float],
        speed: int,
        acceleration: int,
    ) -> None:
        """Convert a complete radian target and send it to every servo."""
        command = {
            self.config.servo_id[name]: self.rad_to_tick(name, radians)
            for name, radians in zip(self.config.joint_names, positions)
        }
        result = self._controller.write_position(
            command,
            speed=speed,
            acceleration=acceleration,
        )
        if isinstance(result, dict):
            failures = [
                servo_id for servo_id, succeeded in result.items()
                if not succeeded
            ]
            if failures:
                raise RuntimeError(f"servo write 실패: ids={failures}")

    def disable_torque(self) -> None:
        """Release every servo torque."""
        self._controller.disable_all_servos()

    def inspect_hold(self):
        """Read STS registers without changing torque, mode or goals."""
        import scservo_sdk as sdk
        if self.config.servo_type != "sts":
            raise RuntimeError("Unsupported servo type for hold check")
        handler = self._controller.packet_handler

        def read(method, motor, address):
            value, result, error = method(motor, address)
            if result != sdk.COMM_SUCCESS or error:
                raise RuntimeError(f"motor={motor} register={address} comm={result} error={error}")
            return value

        rows = {}
        for name in self.config.joint_names:
            motor = self.config.servo_id[name]
            rows[name] = (
                read(handler.read1ByteTxRx, motor, sdk.SMS_STS_MODE),
                read(handler.read1ByteTxRx, motor, sdk.SMS_STS_TORQUE_ENABLE),
                read(handler.read2ByteTxRx, motor, sdk.SMS_STS_GOAL_POSITION_L),
                read(handler.read2ByteTxRx, motor, sdk.SMS_STS_PRESENT_POSITION_L),
            )
        return rows

    def initial_positions(self, rows):
        """Prepare a software hold from actual encoder values, without a bus write."""
        if set(rows) != set(self.config.joint_names):
            raise RuntimeError("incomplete initial position sample")
        positions = []
        for name in self.config.joint_names:
            mode, torque, _, actual = rows[name]
            angle = self.tick_to_rad(name, actual)
            low, high = self.config.limit_rad[name]
            if (mode != 0 or torque != 0 or not 0 <= actual < self.config.ticks_per_rev
                    or not low <= angle <= high):
                raise RuntimeError(f"invalid initial state: {name} {mode=} {torque=} {actual=}")
            positions.append(angle)
        return positions

    def checked_hold(self):
        """Re-sample before enabling. A software target cannot prime STS registers."""
        rows = self.inspect_hold()
        measured = self.initial_positions(rows)
        for name, (_, _, goal, actual) in rows.items():
            if goal != actual:
                raise RuntimeError(f"hold refused: {name} {goal=} {actual=}")
        return measured

    def gripper_step(self, tick):
        """Send one speed-limited STS position command to the bench gripper only."""
        import scservo_sdk as sdk
        if self.config.servo_id["gripper"] != 6 or not 2365 <= tick <= 2459:
            raise RuntimeError("unexpected gripper ID or position")
        result, error = self._controller.packet_handler.WritePosEx(6, tick, 60, 1)
        if result != sdk.COMM_SUCCESS or error:
            raise RuntimeError(f"gripper write failed {result=} {error=}")

    def wrist_step(self, tick):
        """Restricted wrist roll test at the measured G15 pose."""
        self._checked_roll(tick, 3032, 3067)

    def wrist_return_step(self, tick):
        """Restrict the reverse trial to its own measured interval."""
        self._checked_roll(tick, 2950, 3063)

    def _checked_roll(self, tick, first, last):
        import scservo_sdk as sdk
        if (self.config.servo_id.get("wrist_roll") != 5 or
                list(self.config.servo_id.values()).count(5) != 1 or
                not first <= tick <= last):
            raise RuntimeError("unexpected wrist ID or position")
        low, high = self.config.limit_rad["wrist_roll"]
        if not low <= self.tick_to_rad("wrist_roll", tick) <= high:
            raise RuntimeError("wrist limit")
        result, error = self._controller.packet_handler.WritePosEx(5, tick, 60, 1)
        if result != sdk.COMM_SUCCESS or error:
            raise RuntimeError(f"wrist write failed {result=} {error=}")

"""Minimal Feetech servo interface used by the week 6 arm driver."""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import yaml


# G15 STS3215, 4096 ticks/rev. Keep arming independent of the ready-pose tolerance.
HOLD_DRIFT_TICKS = 3
HOLD_SAMPLE_TIMEOUT_S = 0.10
HOLD_SPEED = 60
HOLD_ACCELERATION = 1
# 시작 자세는 손으로 임의로 놓는다(조교 배치). 서보 자체 한계를 이만큼(약 2.2도)까지 넘은 축은
# 토크를 켤 때 한계값으로 잡아 천천히 안쪽으로 당긴다. 더 넘으면 지금처럼 거부한다.
SERVO_LIMIT_CLAMP_TICKS = 25


class TorqueOffError(RuntimeError):
    """Torque release could not be confirmed on every configured axis."""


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
        if len(positions) != len(self.config.joint_names):
            raise ValueError("incomplete joint target")
        ticks = {}
        for name, angle in zip(self.config.joint_names, positions):
            low, high = self.config.limit_rad[name]
            if not low <= angle <= high:
                raise ValueError(f"invalid target: {name}={angle}")
            ticks[name] = self.rad_to_tick(name, angle)
        self._write_ticks(ticks, speed, acceleration)

    def _write_ticks(self, ticks, speed, acceleration, *, deadline=None):
        """Send one STS goal packet. ServoController.write_position enables first."""
        import scservo_sdk as sdk
        handler = self._controller.packet_handler
        group = handler.groupSyncWrite
        group.clearParam()
        try:
            for name in self.config.joint_names:
                motor = self.config.servo_id[name]
                if not handler.SyncWritePosEx(motor, ticks[name], speed, acceleration):
                    raise RuntimeError(f"cannot stage goal: {name}")
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError("hold sample expired")
            if group.txPacket() != sdk.COMM_SUCCESS:
                raise RuntimeError("STS goal transmission failed")
        finally:
            group.clearParam()

    def disable_torque(self) -> None:
        """The controller only logs individual failures, so verify the result."""
        import scservo_sdk as sdk
        try:
            self._controller.disable_all_servos()
            handler = self._controller.packet_handler
            for name, motor in self.config.servo_id.items():
                value, result, error = handler.read1ByteTxRx(motor, sdk.SMS_STS_TORQUE_ENABLE)
                if result != sdk.COMM_SUCCESS or error or value != 0:
                    raise RuntimeError(f"{name}: torque={value} comm={result} error={error}")
        except Exception as exc:
            raise TorqueOffError(f"torque OFF unconfirmed: {exc}") from exc

    def set_position_p_gain(self, gain, names):
        """Write the STS P coefficient (address 21) with torque off, without
        unlocking EEPROM, so the value lasts only until power-off. Verify it."""
        import scservo_sdk as sdk
        gain = int(gain)
        if not 1 <= gain <= 64:
            raise ValueError(f"P gain out of range: {gain}")
        handler = self._controller.packet_handler
        for name in names:
            motor = self.config.servo_id[name]
            torque = self._read(handler.read1ByteTxRx, motor, sdk.SMS_STS_TORQUE_ENABLE)
            if torque != 0:
                raise RuntimeError(f"P gain write requires torque off: {name}")
            result, error = handler.write1ByteTxRx(motor, 21, gain)
            if result != sdk.COMM_SUCCESS or error:
                raise RuntimeError(f"P gain write failed: {name} comm={result} error={error}")
            value = self._read(handler.read1ByteTxRx, motor, 21)
            if value != gain:
                raise RuntimeError(f"P gain readback mismatch: {name}={value}")
        return {name: gain for name in names}

    @staticmethod
    def _read(method, motor, address):
        import scservo_sdk as sdk
        value, result, error = method(motor, address)
        if result != sdk.COMM_SUCCESS or error:
            raise RuntimeError(f"motor={motor} register={address} comm={result} error={error}")
        return value

    def elbow_feedback(self):
        """Read one STS3215 register block, without writing or changing torque."""
        import scservo_sdk as sdk

        motor = self.config.servo_id['elbow_flex']
        first = 40  # torque enable through present current (70), inclusive
        data, result, error = self._controller.packet_handler.readTxRx(motor, first, 31)
        if result != sdk.COMM_SUCCESS or len(data) != 31:
            raise RuntimeError(f"elbow read failed: comm={result} bytes={len(data)}")

        def word(addr):
            i = addr - first
            return data[i] | (data[i + 1] << 8)

        # Preserve raw load/current words, including direction bits. These
        # fields have not been calibrated to mechanical torque or amperes.
        return dict(motor_id=motor, device_error=error, torque=data[0],
                    goal_tick=word(42), position_tick=word(56), speed_raw=word(58),
                    load_raw=word(60), voltage_v=data[22] / 10, temperature_c=data[23],
                    moving=data[26], current_raw=word(69))

    def inspect_hold(self):
        """Read STS registers without changing torque, mode or goals."""
        import scservo_sdk as sdk
        if self.config.servo_type != "sts":
            raise RuntimeError("Unsupported servo type for hold check")
        handler = self._controller.packet_handler

        read = self._read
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

    def _validated_sample(self, rows, torque):
        """Check all motor identities, modes and encoder data before reporting limits."""
        names = self.config.joint_names
        if (len(names) != 6 or len(set(names)) != 6 or set(rows) != set(names)
                or set(self.config.servo_id) != set(names)
                or len(set(self.config.servo_id.values())) != 6
                or any(not 1 <= i < 254 for i in self.config.servo_id.values())):
            raise RuntimeError("incomplete initial position sample")
        positions = []
        violations = []
        for name in names:
            mode, enabled, _, actual = rows[name]
            angle = self.tick_to_rad(name, actual)
            low, high = self.config.limit_rad[name]
            if (mode != 0 or enabled != torque or not 0 <= actual < self.config.ticks_per_rev
                    or not math.isfinite(angle) or self.rad_to_tick(name, angle) != actual):
                raise RuntimeError(f"invalid hold state: {name} {mode=} {enabled=} {actual=}")
            if not low <= angle <= high:
                violations.append(f"{name}={angle:.5f} rad outside [{low}, {high}]")
            positions.append(angle)
        return positions, violations

    def idle_diagnostics(self, rows):
        """Report an out-of-range resting joint only with verified torque off."""
        _, violations = self._validated_sample(rows, torque=0)
        return violations

    def initial_positions(self, rows, *, torque=0):
        """Motion and hold requests always enforce the configured limits."""
        positions, violations = self._validated_sample(rows, torque)
        if violations:
            raise RuntimeError("invalid hold state: " + ", ".join(violations))
        return positions

    def _verify_hold(self, ticks, *, allow_off, start=None, deadline=None):
        rows = self.inspect_hold()
        start = start or ticks
        # 한계로 당기는 축은 목표가 현재 위치와 달라 그 축만 토크가 먼저 켜질 수 있다(12/18 실물).
        # 끔/켬 판정은 나머지 축으로 하고, 당기는 축은 이어서 모두 켜는 단계에서 함께 확인한다.
        pulled = {name for name in ticks if ticks[name] != start[name]}
        # 목표 패킷에 토크가 켜지는 펌웨어는 축을 차례로 읽는 사이에 켜져, 먼저 읽은 축만 꺼짐으로
        # 보일 수 있다(12/18 실물). 제한 시간 안에서만 다시 읽고, 계속 일부만 켜져 있으면 아래에서 거부한다.
        while (allow_off and deadline is not None and time.monotonic() < deadline
               and len({row[1] for name, row in rows.items() if name not in pulled}) > 1):
            rows = self.inspect_hold()
        # Some STS firmwares enable on the first goal packet. A partial enable
        # is a fault, never a reason to energize the remaining axes.
        off = allow_off and all(row[1] == 0 for name, row in rows.items() if name not in pulled)
        checked = {name: (row[0], 0, row[2], row[3]) if off and name in pulled else row
                   for name, row in rows.items()}
        try:
            self.initial_positions(checked, torque=0 if off else 1)
        except RuntimeError as error:
            raise RuntimeError(f"{error}; allow_off={allow_off} pulled={sorted(pulled)} rows={rows}") from None
        for name, (_, _, goal, actual) in rows.items():
            # 한계로 당기는 축은 시작 위치와 목표 사이 어디든 정상이다.
            low = min(start[name], ticks[name]) - HOLD_DRIFT_TICKS
            high = max(start[name], ticks[name]) + HOLD_DRIFT_TICKS
            if goal != ticks[name] or not low <= actual <= high:
                raise RuntimeError(f"hold mismatch: {name} expected={ticks[name]} {goal=} {actual=}")
        return not off

    def enable_hold(self):
        """Only called on an explicit enable request. Roll back even a partial write."""
        import scservo_sdk as sdk
        try:
            first = self.inspect_hold()
            self.initial_positions(first)
            handler = self._controller.packet_handler
            limits = {
                name: (self._read(handler.read2ByteTxRx, motor, sdk.SMS_STS_MIN_ANGLE_LIMIT_L),
                       self._read(handler.read2ByteTxRx, motor, sdk.SMS_STS_MAX_ANGLE_LIMIT_L))
                for name, motor in self.config.servo_id.items()
            }
            deadline = time.monotonic() + HOLD_SAMPLE_TIMEOUT_S
            rows = self.inspect_hold()
            positions = self.initial_positions(rows)
            start = {name: row[3] for name, row in rows.items()}
            ticks = {}
            for name, actual in start.items():
                low, high = limits[name]
                if not (0 <= low <= high < self.config.ticks_per_rev
                        and low - SERVO_LIMIT_CLAMP_TICKS <= actual <= high + SERVO_LIMIT_CLAMP_TICKS):
                    raise RuntimeError(f"outside servo limits: {name}={actual} [{low}, {high}]")
                if abs(actual - first[name][3]) > HOLD_DRIFT_TICKS:
                    raise RuntimeError(f"arm moving during hold request: {name}")
                ticks[name] = min(max(actual, low), high)
            if ticks != start:
                # 반환하는 유지 목표(rad)도 당긴 값으로 맞춘다.
                positions = [self.tick_to_rad(name, ticks[name]) for name in self.config.joint_names]

            # The first potentially energizing packet contains only the fresh
            # raw encoders (or the servo limit they slightly passed), for all axes, with a bounded speed.
            self._write_ticks(ticks, HOLD_SPEED, HOLD_ACCELERATION, deadline=deadline)
            if not self._verify_hold(ticks, allow_off=True, start=start, deadline=deadline):
                group = sdk.GroupSyncWrite(handler, sdk.SMS_STS_TORQUE_ENABLE, 1)
                for motor in self.config.servo_id.values():
                    if not group.addParam(motor, [1]):
                        raise RuntimeError(f"cannot stage torque: {motor}")
                if time.monotonic() > deadline:
                    raise RuntimeError("hold verification expired")
                if group.txPacket() != sdk.COMM_SUCCESS:
                    raise RuntimeError("STS torque transmission failed")
                self._verify_hold(ticks, allow_off=False, start=start)
            if time.monotonic() > deadline:
                raise RuntimeError("hold confirmation expired")
            return positions
        except Exception:
            self.disable_torque()
            raise

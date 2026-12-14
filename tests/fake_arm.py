"""In-memory STS bus for ArmDriver. No serial port or ROS installation needed."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from ros2_ws.src.week06_ee_control.week06_ee_control.hardware_interface import (
    FeetechBus, load_joint_config,
)

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'records/hold_ece3_l72/preflight_now.log'
JOINTS = ROOT / 'ros2_ws/src/week06_ee_control/config/joints.yaml'


class Group:
    """Fallback for PCs without the Jetson SDK."""
    def __init__(self, handler, address, width):
        self.handler, self.address, self.width = handler, address, width
        self.clearParam()

    def clearParam(self):
        self.data = {}

    def addParam(self, motor, data):
        if motor in self.data or len(data) != self.width:
            return False
        self.data[motor] = data
        return True

    def txPacket(self):
        data = [v for motor, values in self.data.items() for v in [motor, *values]]
        return self.handler.syncWriteTxOnly(self.address, self.width, data, len(data))


def fake_handler():
    handler = NS()
    handler.groupSyncWrite = Group(handler, 41, 7)
    handler.SyncWritePosEx = lambda motor, pos, speed, acc: handler.groupSyncWrite.addParam(
        motor, [acc, pos & 255, pos >> 8, 0, 0, speed & 255, speed >> 8])
    return handler


class VirtualSTS:
    def __init__(self, monkeypatch, auto_enable=True):
        try:
            import scservo_sdk as sdk
        except ImportError:
            sdk = NS(COMM_SUCCESS=0, SMS_STS_MODE=33, SMS_STS_TORQUE_ENABLE=40,
                     SMS_STS_GOAL_POSITION_L=42, SMS_STS_PRESENT_POSITION_L=56,
                     SMS_STS_MIN_ANGLE_LIMIT_L=9, SMS_STS_MAX_ANGLE_LIMIT_L=11,
                     GroupSyncWrite=Group)
            monkeypatch.setitem(sys.modules, 'scservo_sdk', sdk)
            self.packet_handler = fake_handler()
        else:
            # Exercise the pinned SDK's packet builder if installed. No port.
            self.packet_handler = sdk.sms_sts(None)
        self.packet_handler.syncWriteTxOnly = self.transmit
        self.packet_handler.read1ByteTxRx = self.packet_handler.read2ByteTxRx = self.read
        self.auto_enable = auto_enable
        self.bus = object.__new__(FeetechBus)
        self.bus.config = load_joint_config(JOINTS)
        self.bus._controller = self
        line = LOG.read_text(encoding='utf-8').splitlines()[1]
        rows = ast.literal_eval(line[line.index('{'):])
        self.reg = {self.bus.config.servo_id[k]: {9: 0, 11: 4095, 33: mode, 40: enabled,
                                                 42: goal, 56: current}
                    for k, (mode, enabled, goal, current) in rows.items()}
        self.packets = []
        self.on_packet = None
        self.releases = 0

    def read(self, motor, address):
        return self.reg[motor][address], 0, 0

    def read_all_positions(self):
        return {motor: r[56] for motor, r in self.reg.items()}

    def transmit(self, address, width, data, length):
        assert len(data) == length == 6 * (1 + width)
        assert (address, width) in ((41, 7), (40, 1))
        commands = {data[i]: data[i+1:i+1+width] for i in range(0, length, width+1)}
        assert set(commands) == set(self.reg)
        self.packets.append((address, commands))
        for motor, payload in commands.items():
            r = self.reg[motor]
            if address == 41:
                r[42] = payload[1] + 256 * payload[2]
                if self.auto_enable:
                    r[40] = 1
            else:
                assert payload == [1]
                r[40] = 1
        if self.on_packet:
            return self.on_packet(address)
        return 0

    def disable_all_servos(self):
        self.releases += 1
        for r in self.reg.values():
            r[40] = 0

    def follow(self):
        for r in self.reg.values():
            if r[40]:
                r[56] = r[42]

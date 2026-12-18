"""Replay the G15 preflight at the register and driver callback boundaries."""
import importlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from tests.fake_arm import VirtualSTS
from ros2_ws.src.week06_ee_control.week06_ee_control import hardware_interface as hw

PACKAGE = 'ros2_ws.src.week06_ee_control.week06_ee_control'


@pytest.fixture
def arm(monkeypatch):
    class Node:
        def __init__(self, name):
            self.ns = 10**9
            self.logger = Mock()

        def get_clock(self):
            return NS(now=lambda: NS(nanoseconds=self.ns))

        def get_logger(self):
            return self.logger

        def declare_parameter(self, key, default):
            return NS(value=default)

        create_publisher = create_subscription = create_timer = Mock()

    sim = VirtualSTS(monkeypatch)
    modules = {
        'rclpy': NS(), 'rclpy.node': NS(Node=Node),
        'sensor_msgs.msg': NS(JointState=NS), 'std_msgs.msg': NS(Bool=NS),
        'ament_index_python.packages': NS(get_package_share_directory=Mock()),
    }
    with patch.dict(sys.modules, modules):
        driver = importlib.import_module(PACKAGE + '.arm_driver').ArmDriver(sim.bus)
        yield sim, driver


def request(driver, enable=True):
    driver._on_torque(NS(data=enable))
    driver._control_step()


@pytest.mark.parametrize('auto', [True, False])
def test_real_log_hold_no_motion_until_new_ik_command(arm, auto):
    sim, driver = arm
    sim.auto_enable = auto
    bus = sim.bus
    assert list(sim.read_all_positions().values()) == [2059, 997, 3092, 2493, 2954, 2451]
    assert [r[42] for r in sim.reg.values()] == [0, 0, 0, 0, 2950, 2459]
    bus.initial_positions(bus.inspect_hold())
    driver._control_step()
    assert not sim.packets
    old = NS(name=bus.config.joint_names, position=[0.] * 6,
             header=NS(stamp=NS(sec=0, nanosec=999999999)))
    request(driver)
    assert driver._torque_enabled
    assert [a for a, _ in sim.packets] == ([41] if auto else [41, 40])
    assert all(r[42] == r[56] and r[40] == 1 for r in sim.reg.values())
    assert driver._target == driver._commanded == bus.read_positions()
    assert all(p[0] == hw.HOLD_ACCELERATION and p[5] + 256*p[6] == hw.HOLD_SPEED
               for p in sim.packets[0][1].values())

    driver._on_target(old)  # A pre-enable packet delivered late.
    driver._last_write_time -= 1
    request(driver)  # Repeated true must not re-prime the bus.
    assert len(sim.packets) == (1 if auto else 2)
    driver.ns += 10
    old.header.stamp = NS(sec=1, nanosec=10)
    driver._on_target(old)
    driver._control_step()
    # Speed-limited first step. Arm joints move in proportion, so the farthest one
    # (shoulder lift) sets the pace and the nearly arrived pan barely moves.
    assert 0 < sim.reg[2][42] - 997 <= 7
    for motor, before, cap in zip(sim.reg, (2059, 997, 3092, 2493, 2954, 2451), (7, 7, 7, 10, 14, 14)):
        assert abs(sim.reg[motor][42] - before) <= cap
    count = len(sim.packets)
    driver._last_target_time -= 1
    driver._last_write_time -= 1
    driver._control_step()
    driver._on_target(old)
    driver._control_step()
    assert len(sim.packets) == count
    request(driver, False)
    assert not driver._torque_enabled and driver._target is None
    assert all(r[40] == 0 for r in sim.reg.values())
    sim.reg[1][56] = 2100  # Manually moved while released.
    request(driver)
    assert driver._torque_enabled and sim.reg[1][42] == 2100


def test_stream_started_while_off_cannot_move_arm_on_enable(arm):
    sim, driver = arm
    message = NS(name=sim.bus.config.joint_names, position=[0.] * 6,
                 header=NS(stamp=NS(sec=1, nanosec=0)))
    with patch(PACKAGE + '.arm_driver.time') as clock:
        clock.monotonic.return_value = 1.
        driver._on_target(message)
        request(driver)
        for i in range(1, 20):
            clock.monotonic.return_value = 1 + .04 * i
            driver.ns = round(clock.monotonic.return_value * 1e9)
            message.header.stamp.nanosec = driver.ns - 10**9
            driver._on_target(message)
            driver._control_step()
        assert driver._torque_enabled and len(sim.packets) == 1
        clock.monotonic.return_value = 2.1
        driver.ns = 2_100_000_000
        message.header.stamp = NS(sec=2, nanosec=100000000)
        driver._on_target(message)
        driver._control_step()
        assert len(sim.packets) == 2


@pytest.mark.parametrize('fault', ['wrong_goal', 'moved', 'mixed', 'tx', 'mode', 'readback'])
def test_partial_or_bad_goal_releases_every_axis_and_does_not_retry(arm, fault):
    sim, driver = arm

    def fail(address):
        assert address == 41
        if fault == 'tx':
            return -1
        if fault == 'readback':
            sim.packet_handler.read2ByteTxRx = lambda *_: (0, -1, 0)
        elif fault == 'mixed':
            sim.reg[5][40] = 0
        elif fault == 'moved':
            sim.reg[3][56] += hw.HOLD_DRIFT_TICKS + 1
        elif fault == 'mode':
            sim.reg[3][33] = 1
        else:
            sim.reg[2][42] += 1
        return 0

    sim.on_packet = fail
    request(driver)
    driver._control_step()
    assert not driver._torque_enabled and not driver._torque_requested
    assert driver._target is driver._commanded is None
    assert sim.releases == 1 and len(sim.packets) == 1
    assert all(r[40] == 0 for r in sim.reg.values())
    driver.logger.error.assert_called_once()


@pytest.mark.parametrize('fault', ['missing_enable', 'tx', 'goal_mismatch', 'enable_failure'])
def test_explicit_enable_after_readback_only(arm, fault):
    sim, driver = arm
    sim.auto_enable = False

    def fail(address):
        if address == 41:
            if fault == 'goal_mismatch':
                sim.reg[2][42] = 0
        elif fault == 'tx':
            return -1
        elif fault == 'missing_enable':
            sim.reg[1][40] = 0
        else:
            sim.reg[4][56] -= 10
        return 0

    sim.on_packet = fail
    request(driver)
    assert not driver._torque_enabled and sim.releases == 1
    assert all(r[40] == 0 for r in sim.reg.values())
    assert len(sim.packets) == (1 if fault == 'goal_mismatch' else 2)


@pytest.mark.parametrize('fault', ['mode', 'torque', 'range', 'limit', 'moving', 'old', 'read', 'stage'])
def test_bad_input_prevents_position_packet(arm, fault, monkeypatch):
    sim, driver = arm
    handler = sim.packet_handler
    if fault == 'mode':
        sim.reg[1][33] = 1
    elif fault == 'torque':
        sim.reg[2][40] = 1
    elif fault == 'range':
        sim.reg[2][56] = 0
    elif fault == 'limit':
        sim.reg[3][11] = 3000
    elif fault == 'moving':
        read = sim.bus.inspect_hold
        def unstable():
            sim.reg[1][56] += 5
            return read()
        sim.bus.inspect_hold = unstable
    elif fault == 'old':
        monkeypatch.setattr(hw, 'time', NS(monotonic=Mock(side_effect=[0., 1.])))
    elif fault == 'read':
        handler.read2ByteTxRx = lambda *_: (0, 0, 1)
    else:
        handler.SyncWritePosEx = lambda *_: False
    request(driver)
    assert sim.releases == 1
    assert not sim.packets and not driver._torque_enabled
    assert all(r[40] == 0 for r in sim.reg.values())


def test_release_failure_blocks_new_enable_until_confirmed(arm):
    sim, driver = arm
    request(driver)
    with patch.object(sim, 'disable_all_servos'):
        request(driver, False)
        request(driver)
        assert driver._release_pending and not driver._torque_enabled
        assert len(sim.packets) == 1
    driver._control_step()
    assert not driver._release_pending and not driver._torque_requested
    assert all(r[40] == 0 for r in sim.reg.values())


def test_small_drift_keeps_sampled_goal_not_old_goal(arm):
    sim, driver = arm
    def drift(_):
        sim.reg[1][56] += hw.HOLD_DRIFT_TICKS
        return 0
    sim.on_packet = drift
    request(driver)
    assert driver._torque_enabled and sim.reg[1][42] == 2059
    assert driver._target[0] == sim.bus.tick_to_rad('shoulder_pan', 2059)


def test_shoulder_recovery_only(arm):
    sim, driver = arm
    sim.reg[2][56] = 887
    request(driver)
    assert driver._torque_enabled
    assert sim.reg[2][42] == 887
    for i, tick in enumerate([883, 887, 890], 1):
        driver.ns += 1
        q = list(driver._commanded)
        q[1] = sim.bus.tick_to_rad('shoulder_lift', tick)
        driver._on_target(NS(name=sim.bus.config.joint_names, position=q,
                             header=NS(stamp=NS(sec=1, nanosec=i))))
        assert driver._target[1] == sim.bus.tick_to_rad('shoulder_lift', max(887, tick))


@pytest.mark.parametrize('fault', ['lag', 'goal', 'torque', 'read'])
def test_timeout_reads_hold_once_without_rearming(arm, fault):
    sim, driver = arm
    request(driver)
    motor = sim.reg[3]
    motor[56] -= 8
    if fault == 'goal':
        motor[42] += 3
    if fault == 'torque':
        motor[40] = 0
    if fault == 'read':
        sim.packet_handler.read2ByteTxRx = lambda *_: (0, -1, 0)
    registers = motor.copy()
    count = len(sim.packets)
    driver._last_target_time = -1.
    with patch.object(sim.bus, 'inspect_hold', wraps=sim.bus.inspect_hold) as inspect:
        driver._control_step()
        driver._control_step()
        inspect.assert_called_once()
    assert len(sim.packets) == count and motor == registers
    if fault == 'lag':
        assert any('elbow_flex' in c.args[0] and 'error_ticks=8' in c.args[0]
                   for c in driver.logger.info.call_args_list)
    else:
        driver.logger.error.assert_called_once()


def test_elbow_block_read_without_writes(arm):
    sim, driver = arm
    block = [0] * 31
    block[0] = 1
    block[2:4] = [255, 11]
    block[16:24] = [7, 12, 1, 128, 22, 4, 119, 29]
    block[26] = 1
    block[29:31] = [4, 128]
    read = Mock(return_value=(block, 0, 2))
    sim.packet_handler.readTxRx = read
    assert sim.bus.elbow_feedback() == dict(
        motor_id=3, device_error=2, torque=1, goal_tick=3071, position_tick=3079,
        speed_raw=32769, load_raw=1046, voltage_v=11.9, temperature_c=29,
        moving=1, current_raw=32772)
    read.assert_called_once_with(3, 40, 31)
    assert not sim.packets and not driver._torque_enabled
    for response in [([], -1, 0), (block[:-1], 0, 0)]:
        read.return_value = response
        with pytest.raises(RuntimeError, match='elbow read failed'):
            sim.bus.elbow_feedback()


def test_elbow_diagnostics_no_bus_access_while_releasing_or_unobserved(arm):
    sim, driver = arm
    driver._elbow_pub = Mock()
    with patch.object(sim.bus, 'elbow_feedback') as read:
        driver._elbow_pub.get_subscription_count.return_value = 0
        driver._publish_elbow_feedback()
        driver._release_pending = True
        driver._elbow_pub.get_subscription_count.return_value = 1
        driver._publish_elbow_feedback()
        read.assert_not_called()


@pytest.mark.parametrize('auto', [True, False])
def test_small_servo_limit_overshoot_holds_at_limit(arm, auto):
    # 12/18 손으로 놓은 시작 자세: elbow 3092, 서보 한계 [872, 3089] → 한계로 당겨 유지한다.
    sim, driver = arm
    sim.auto_enable = auto
    actual = sim.reg[3][56]
    sim.reg[3][11] = actual - 3
    if not auto:
        # 실물 펌웨어: 목표가 현재 위치와 다른 축만 목표 패킷에 토크가 켜진다.
        def pulled_only(address):
            if address == 41:
                sim.reg[3][40] = 1
            return 0
        sim.on_packet = pulled_only
    request(driver)
    assert driver._torque_enabled
    assert all(r[40] == 1 for r in sim.reg.values())
    assert sim.reg[3][42] == actual - 3
    assert driver._target[2] == sim.bus.tick_to_rad('elbow_flex', actual - 3)
    assert all(sim.reg[m][42] == sim.reg[m][56] for m in (1, 2, 4, 5, 6))


def test_large_servo_limit_overshoot_still_refused(arm):
    sim, driver = arm
    sim.reg[3][11] = sim.reg[3][56] - hw.SERVO_LIMIT_CLAMP_TICKS - 1
    request(driver)
    assert not driver._torque_enabled and not sim.packets


def test_axis_read_before_auto_enable_is_read_again(arm):
    # 12/18 실물: 첫 축을 읽은 직후 토크가 켜져 그 축만 꺼짐으로 보였다.
    sim, driver = arm
    sim.auto_enable = True
    read, stale = sim.bus.inspect_hold, []

    def inspect():
        rows = read()
        if sim.packets and not stale:
            stale.append(True)
            mode, _, goal, actual = rows['shoulder_pan']
            rows['shoulder_pan'] = (mode, 0, goal, actual)
        return rows
    sim.bus.inspect_hold = inspect
    request(driver)
    assert stale and driver._torque_enabled
    assert all(r[40] == 1 for r in sim.reg.values())

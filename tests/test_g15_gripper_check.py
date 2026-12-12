import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/src/week06_ee_control"))
from week06_ee_control.gripper_check import GripperCheck, WristCheck, WristReturnCheck
sys.path.pop(0)


def make():
    rows = {n: (0, 0, 0, t) for n, t in GripperCheck.reference.items()}
    bus = Mock()
    bus.inspect_hold.return_value = rows
    bus.gripper_step.side_effect = lambda t: rows.update(gripper=(0, 1, t, t))
    bus.disable_torque.side_effect = lambda: rows.update(gripper=(0, 0, 2459, 2459))
    return GripperCheck(bus), rows


def test_open():
    check, rows = make()
    with patch('week06_ee_control.gripper_check.time.monotonic', side_effect=[i*.06 for i in range(40)]):
        for _ in range(26):
            result = check.step()
    assert result == 2459
    assert [c.args[0] for c in check.bus.gripper_step.call_args_list] == list(range(2387,2460,3))
    check.stop()
    with pytest.raises(RuntimeError):
        check.step()


@pytest.mark.parametrize('row', [(0,1,0,997), (0,0,0,1006), (1,0,0,997)])
def test_reject(row):
    check, rows = make()
    rows['shoulder_lift'] = row
    with pytest.raises(RuntimeError):
        check.step()
    check.bus.gripper_step.assert_not_called()


def test_timeout():
    check, rows = make()
    check.step()
    check.last -= 1
    with pytest.raises(RuntimeError, match='timeout'):
        check.step()
    check.stop()
    assert check.bus.gripper_step.call_count == 1


def test_lag_pauses_then_stops():
    check, rows = make()
    check.step()
    check.goal = 2396
    rows['gripper'] = (0, 1, 2396, 2387)
    check.last -= .06
    assert check.step() is None
    check.bus.gripper_step.assert_called_once_with(2387)
    rows['gripper'] = (0, 1, 2396, 2386)
    with pytest.raises(RuntimeError, match="tracking error"):
        check.step()
    check.stop()
    check.bus.disable_torque.assert_called_once()


def test_wrist_only():
    bus = Mock()
    rows = {n: (0, 0, 0, t) for n, t in WristCheck.reference.items()}
    bus.inspect_hold.return_value = rows
    bus.wrist_step.side_effect = lambda t: rows.update(wrist_roll=(0, 1, t, t))
    check = WristCheck(bus)
    with patch('week06_ee_control.gripper_check.time.monotonic', side_effect=[i*.06 for i in range(40)]):
        for _ in range(14):
            result = check.step()
    assert result == 3067
    assert [c.args[0] for c in bus.wrist_step.call_args_list] == list(range(3033,3067,3))+[3067]
    bus.gripper_step.assert_not_called()
    rows['elbow_flex'] = (0, 1, 0, 3092)
    with pytest.raises(RuntimeError):
        check.step()


@pytest.mark.parametrize("lag,advance", [(6,3), (7,2), (8,1), (9,0)])
def test_gripper_bounds(lag, advance):
    check, rows = make()
    check.step()
    check.goal = 2387 + lag
    rows["gripper"] = (0, 1, check.goal, 2387)
    check.last -= .1
    assert check.step() is None
    assert check.goal == 2387 + lag + advance
    assert check.bus.gripper_step.call_count == 1 + int(advance > 0)
    # A stalled encoder must still reach the timeout without another write.
    rows["gripper"] = (0, 1, check.goal, 2387)
    check.last -= .3
    with pytest.raises(RuntimeError, match="actual=2387"):
        check.step()
    check.stop()
    assert check.bus.gripper_step.call_count == 1 + int(advance > 0)


def test_wrist_keeps_original_pause():
    bus = Mock()
    rows = {n: (0, 0, 0, t) for n, t in WristCheck.reference.items()}
    bus.inspect_hold.return_value = rows
    check = WristCheck(bus)
    check.step()
    check.goal = 3040
    rows["wrist_roll"] = (0, 1, 3040, 3033)
    check.last -= .1
    assert check.step() is None
    bus.wrist_step.assert_called_once_with(3033)


@pytest.mark.parametrize("stall", [False, True])
def test_reverse_roll(stall):
    bus = Mock()
    rows = {n: (0, 0, 0, t) for n, t in WristReturnCheck.reference.items()}
    bus.inspect_hold.return_value = rows
    bus.wrist_return_step.side_effect = lambda t: rows.update(wrist_roll=(0, 1, t, t))
    check = WristReturnCheck(bus)
    with patch('week06_ee_control.gripper_check.time.monotonic', side_effect=[i*.06 for i in range(45)]):
        for i in range(40):
            result = check.step()
            if stall and i == 4:
                rows['wrist_roll'] = (0, 1, check.goal, check.goal+10)
                with pytest.raises(RuntimeError, match="tracking error"):
                    check.step()
                break
    if not stall:
        assert result == 2950
        assert [c.args[0] for c in bus.wrist_return_step.call_args_list] == list(range(3063,2950,-3))+[2950]
    bus.gripper_step.assert_not_called()
    bus.wrist_step.assert_not_called()

from pathlib import Path
from unittest.mock import Mock
import pytest
from ros2_ws.src.week06_ee_control.week06_ee_control.hardware_interface import (
    FeetechBus, load_joint_config,
)


@pytest.fixture
def arm():
    bus = object.__new__(FeetechBus)
    bus.config = load_joint_config(Path(__file__).resolve().parents[1] /
                                 'ros2_ws/src/week06_ee_control/config/joints.yaml')
    bus._controller = Mock()
    ticks = [2059,997,3092,2493,2954,2451]
    rows = dict(reversed([(k,(0,0,0,v)) for k,v in zip(bus.config.joint_names,ticks)]))
    return bus, rows, ticks


def test_initial_positions(arm):
    bus, rows, ticks = arm
    q = bus.initial_positions(rows)
    assert [bus.rad_to_tick(k,a) for k,a in zip(bus.config.joint_names,q)] == ticks
    bus._controller.assert_not_called()
    assert not bus._controller.mock_calls


@pytest.mark.parametrize('value', [None,(0,1,0,2059),(1,0,0,2059),(0,0,0,0)])
def test_bad_sample(arm,value):
    bus, rows, _ = arm
    if value is None:
        del rows['shoulder_pan']
    else:
        rows['shoulder_pan'] = value
    with pytest.raises(RuntimeError):
        bus.initial_positions(rows)


def test_previous_goals_do_not_change_initial_pose(arm):
    bus, rows, _ = arm
    old = bus.initial_positions(rows)
    rows = {k: (0, 0, t + 8, t) for k, (_, _, _, t) in rows.items()}
    assert bus.initial_positions(rows) == old
    assert not bus._controller.mock_calls


def test_outside_resting_pose_is_observable_but_never_a_hold(arm):
    bus, rows, _ = arm
    rows['shoulder_lift'] = (0, 0, 0, 830)
    assert 'shoulder_lift' in bus.idle_diagnostics(rows)[0]
    with pytest.raises(RuntimeError, match='shoulder_lift'):
        bus.initial_positions(rows)
    rows['wrist_flex'] = (0, 1, 0, 2708)
    with pytest.raises(RuntimeError, match='wrist_flex'):
        bus.idle_diagnostics(rows)
    assert not bus._controller.mock_calls


def test_idle_sample_rejects_bad_ticks(arm):
    bus, rows, _ = arm
    assert bus.idle_diagnostics(rows) == []
    rows['shoulder_lift'] = (0, 0, 0, 4096)
    with pytest.raises(RuntimeError):
        bus.idle_diagnostics(rows)

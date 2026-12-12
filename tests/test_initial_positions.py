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
    bus.inspect_hold = Mock(return_value=rows)
    with pytest.raises(RuntimeError, match='hold refused'):
        bus.checked_hold()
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


def test_refresh(arm):
    bus, rows, _ = arm
    old = bus.initial_positions(rows)
    rows = {k:(0,0,t,t) for k,(_,_,_,t) in rows.items()}
    rows['shoulder_pan'] = (0,0,2060,2060)
    bus.inspect_hold = Mock(return_value=rows)
    assert bus.checked_hold()[0] != old[0]

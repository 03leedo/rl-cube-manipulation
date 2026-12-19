"""Offline checks for the GA3B cube-center start area on Jetson."""
import math
from types import SimpleNamespace

import pytest


@pytest.fixture
def check_position(monkeypatch):
    pytest.importorskip('termios', reason='Jetson standby uses a POSIX terminal')
    from evaluation_1219.jetson.robot import standby

    monkeypatch.delenv('G15_PRACTICE_ZONE', raising=False)

    def check(x, y):
        cube = dict(valid=True, x_m=x, y_m=y, yaw_rad=0.)
        trial = SimpleNamespace(input_errors={}, occluded_since=None,
                                snapshot=lambda now: ([0.] * 5 + [.62], None, cube))
        return standby.current(trial)[1]

    return check


@pytest.mark.parametrize('x', [.27, .30, .33])
@pytest.mark.parametrize('y', [-.06, 0., .06])
def test_accept_center_edges_and_corners(check_position, x, y):
    assert tuple(check_position(x, y)) == (x, y)


@pytest.mark.parametrize('x, y', [
    (math.nextafter(.27, -math.inf), 0.),
    (math.nextafter(.33, math.inf), 0.),
    (.30, math.nextafter(-.06, -math.inf)),
    (.30, math.nextafter(.06, math.inf)),
])
def test_reject_just_outside(check_position, x, y):
    with pytest.raises(ValueError, match='outside official start area'):
        check_position(x, y)

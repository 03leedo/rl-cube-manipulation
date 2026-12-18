"""실물 전용 Z 처짐 적분 보정 (12/18 xyz_sac: 뻗으면 2~3 cm 처짐, 접근 중 큐브를 밀고 운반 중 못 놓음)."""
from types import SimpleNamespace

import numpy as np
import pytest

from robot.adapter import Target
from robot.control import Phase
from robot.runner import Trial


def trial(gain=0.1, limit=0.035, real=True):
    arm = SimpleNamespace(real={'z_sag_gain': gain, 'z_sag_limit_m': limit},
                          hardware={'pose_range_limit': {'Z_LIMIT': [-0.05, 0.25]}})
    return SimpleNamespace(arm=arm, args=SimpleNamespace(real=real), z_sag=0.0)


def target(z=0.06):
    return Target((0.40, -0.04, z), 0.56, 0.0, False, 0.2)


def sag(t, tgt, fk_z, phase=Phase.TRANSPORT):
    return Trial.compensate_sag(t, tgt, (0.40, -0.04, fk_z), None, phase)


def test_sagging_arm_target_rises_until_limit():
    t = trial()
    zs = [sag(t, target(), 0.035).frame_xyz[2] for _ in range(30)]  # FK stays 25 mm low
    assert zs[0] == pytest.approx(0.06 + 0.0025)
    assert np.all(np.diff(zs) >= 0)
    assert zs[-1] == pytest.approx(0.06 + 0.035)  # a stalled arm saturates at the limit


def test_settles_when_arm_follows():
    t = trial()
    fk = 0.035
    for _ in range(60):
        z = sag(t, target(), fk).frame_xyz[2]
        fk = z - 0.025  # arm always sags 25 mm below what it is sent
    assert fk == pytest.approx(0.06, abs=1e-3) and t.z_sag == pytest.approx(0.025, abs=1e-3)


def test_correction_capped_by_limit():
    t = trial(limit=0.01)
    for _ in range(50):
        z = sag(t, target(), 0.02).frame_xyz[2]
    assert z == pytest.approx(0.07)


def test_never_pushes_down_on_contact():
    t = trial()
    out = sag(t, target(0.02), 0.03, phase=Phase.LOWER_RELEASE)
    assert out.frame_xyz[2] == pytest.approx(0.02) and t.z_sag == 0.0


def test_correction_bleeds_off_when_arm_overshoots():
    t = trial()
    for _ in range(10):
        sag(t, target(), 0.035)
    before = t.z_sag
    sag(t, target(), 0.07)  # arm now above the desired height
    assert t.z_sag < before


def test_approach_sag_is_compensated():
    """12/18 4th xyz run: the open jaws sagged onto the cube during APPROACH and pushed it."""
    t = trial()
    out = sag(t, target(), 0.035, phase=Phase.APPROACH)
    assert out.frame_xyz[2] == pytest.approx(0.06 + 0.0025)


def test_close_holds_correction_without_integrating():
    t = trial()
    for _ in range(4):
        sag(t, target(), 0.035, phase=Phase.APPROACH)
    held = t.z_sag
    out = sag(t, target(0.03), 0.01, phase=Phase.CLOSE)  # large gap: would grow if integrated
    assert t.z_sag == pytest.approx(held) and out.frame_xyz[2] == pytest.approx(0.03 + held)
    out = sag(t, target(0.03), 0.05, phase=Phase.CLOSE)  # arm above: would shrink if integrated
    assert t.z_sag == pytest.approx(held)


def test_off_in_sim_and_when_zero():
    for t, phase in ((trial(real=False), Phase.APPROACH), (trial(real=False), Phase.TRANSPORT),
                     (trial(gain=0.0), Phase.APPROACH), (trial(gain=0.0), Phase.TRANSPORT)):
        tgt = target()
        out = Trial.compensate_sag(t, tgt, (0.40, -0.04, 0.03), None, phase)
        assert out is tgt and t.z_sag == 0.0

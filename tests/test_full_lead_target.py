"""실물 xyz_sac: APPROACH·LIFT·TRANSPORT 목표를 직전 목표에 이어 쌓기 (12/18 접근·운반 느림)."""
from types import SimpleNamespace

import pytest

from robot.control import ControlCommand, Phase
from robot.runner import Trial
from tests.test_phase_controller import state


class Full:
    min_height, max_height = 0.0, 0.08

    def __init__(self, xy):
        self.xy = xy

    def goal_xy(self, s):
        return self.xy


def trial(lead=0.025, real=True):
    return SimpleNamespace(arm=SimpleNamespace(real={'policy_target_lead_m': lead}),
                           args=SimpleNamespace(real=real), lead_anchor=None)


def command(xyz, phase=Phase.TRANSPORT, used=True):
    return ControlCommand(tuple(xyz), 0.0, False, phase, policy_used=used)


def lead(t, controller, s, cmd):
    return Trial.lead_target(t, controller, s, cmd)


def test_transport_steps_accumulate_while_arm_lags():
    t, c = trial(), Full((0.39, 0.0))
    s = state(eef_position_m=(0.25, 0.0, 0.045))
    xs = [lead(t, c, s, command((0.258, 0.0, 0.045))).target_position_m[0] for _ in range(5)]
    assert xs == pytest.approx([0.258, 0.266, 0.274, 0.275, 0.275])


def test_lift_z_is_not_stacked():
    t, c = trial(), Full((0.39, 0.0))
    s = state(eef_position_m=(0.29, -0.06, 0.06))
    zs = [lead(t, c, s, command((0.29, -0.06, 0.068), phase=Phase.LIFT)).target_position_m[2]
          for _ in range(4)]
    assert zs == pytest.approx([0.068] * 4)


def test_lead_never_passes_place_point():
    t, c = trial(), Full((0.26, 0.0))
    s = state(eef_position_m=(0.25, 0.0, 0.045))
    for _ in range(4):
        cmd = lead(t, c, s, command((0.258, 0.0, 0.045)))
    assert cmd.target_position_m[0] == pytest.approx(0.26)


def test_approach_steps_accumulate_but_stop_at_cube():
    """12/18 4th xyz run: approach crept at 1.5 cm/s and timed out."""
    t, c = trial(), Full((0.27, 0.0))
    s = state(eef_position_m=(0.25, 0.0, 0.045))
    xs = [lead(t, c, s, command((0.258, 0.0, 0.05), phase=Phase.APPROACH)).target_position_m[0]
          for _ in range(5)]
    assert xs == pytest.approx([0.258, 0.266, 0.27, 0.27, 0.27])


def test_anchor_restarts_on_phase_change():
    t, c = trial(), Full((0.39, 0.0))
    s = state(eef_position_m=(0.25, 0.0, 0.045))
    for _ in range(3):
        lead(t, c, s, command((0.258, 0.0, 0.045), phase=Phase.APPROACH))
    out = lead(t, c, s, command((0.258, 0.0, 0.045), phase=Phase.LIFT))
    assert out.target_position_m[0] == pytest.approx(0.258)


def test_unchanged_for_close_sim_rule_and_zero():
    c, s = Full((0.39, 0.0)), state(eef_position_m=(0.25, 0.0, 0.045))
    for t, cmd in ((trial(), command((0.258, 0.0, 0.045), phase=Phase.CLOSE)),
                   (trial(real=False), command((0.258, 0.0, 0.045))),
                   (trial(lead=0.0), command((0.258, 0.0, 0.045))),
                   (trial(), command((0.258, 0.0, 0.045), used=False))):
        lead(t, c, s, cmd)
        assert lead(t, c, s, cmd) is cmd and t.lead_anchor is None


def test_phase_controller_is_untouched():
    """The 8-phase controller has no height limits: no lead there on this branch."""
    t = trial()
    goal = SimpleNamespace(goal_xy=lambda s: (0.39, 0.0))
    s = state(eef_position_m=(0.25, 0.0, 0.045))
    cmd = command((0.258, 0.0, 0.045))
    assert lead(t, goal, s, cmd) is cmd

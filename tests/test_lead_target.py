"""실물 정책 단계 목표를 직전 목표에 이어 쌓기 (12/18 접근·운반 느림)."""
from types import SimpleNamespace

import pytest

from robot.control import ControlCommand, Phase
from robot.runner import Trial
from tests.test_phase_controller import state


class Goal:
    def __init__(self, xy):
        self.xy = xy

    def goal_xy(self, s):
        return self.xy


def trial(lead=0.025, real=True):
    return SimpleNamespace(arm=SimpleNamespace(real={'policy_target_lead_m': lead}),
                           args=SimpleNamespace(real=real), lead_anchor=None)


def command(xy, phase=Phase.APPROACH, used=True):
    return ControlCommand((*xy, 0.12), 0.0, True, phase, policy_used=used)


def lead(t, controller, s, cmd):
    return Trial.lead_target(t, controller, s, cmd)


def test_steps_accumulate_while_arm_lags():
    t, goal = trial(), Goal((0.40, 0.0))
    s = state(eef_position_m=(0.20, 0.0, 0.12))
    xs = [lead(t, goal, s, command((0.208, 0.0))).target_position_m[0] for _ in range(5)]
    # 측정 위치는 그대로인데 목표는 8 mm씩 앞서다가 25 mm에서 멈춘다.
    assert xs == pytest.approx([0.208, 0.216, 0.224, 0.225, 0.225])


def test_lead_never_passes_goal():
    t, goal = trial(), Goal((0.21, 0.0))
    s = state(eef_position_m=(0.20, 0.0, 0.12))
    for _ in range(4):
        cmd = lead(t, goal, s, command((0.208, 0.0)))
    assert cmd.target_position_m[0] == pytest.approx(0.21)


def test_off_in_sim_rule_phases_and_when_zero():
    goal, s = Goal((0.40, 0.0)), state(eef_position_m=(0.20, 0.0, 0.12))
    for t, cmd in ((trial(real=False), command((0.208, 0.0))),
                   (trial(lead=0.0), command((0.208, 0.0))),
                   (trial(), command((0.208, 0.0), phase=Phase.ALIGN_DESCEND)),
                   (trial(), command((0.208, 0.0), used=False))):
        lead(t, goal, s, cmd)
        assert lead(t, goal, s, cmd) is cmd and t.lead_anchor is None


def test_new_phase_restarts_from_measurement():
    t, goal = trial(), Goal((0.40, 0.0))
    s = state(eef_position_m=(0.20, 0.0, 0.12))
    lead(t, goal, s, command((0.208, 0.0)))
    lead(t, goal, s, command((0.208, 0.0)))
    cmd = lead(t, goal, s, command((0.208, 0.0), phase=Phase.TRANSPORT))
    assert cmd.target_position_m[0] == pytest.approx(0.208)

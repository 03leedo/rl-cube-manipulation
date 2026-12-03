import numpy as np
import pytest

from learning.env import RewardConfig, RewardStep, compute_reward

BASE = RewardConfig(variant="baseline", action_change_weight=0.0)
SMOOTH = RewardConfig(variant="smooth", action_change_weight=0.05)


def step(**overrides):
    values = dict(d_before=0.05, d_after=0.04, same_destination=True,
                  action=np.array([1.0, 0.0]), previous_action=np.array([0.0, 0.0]),
                  policy_active=True, success=False, failure=False)
    values.update(overrides)
    return RewardStep(**values)


def test_progress_rewards_getting_closer():
    reward, terms = compute_reward(step(), BASE)
    assert terms["progress"] == pytest.approx(10.0 * 0.01)
    assert reward == pytest.approx(0.1)


def test_no_progress_reward_when_destination_changes():
    _, terms = compute_reward(step(d_before=0.0, d_after=0.09, same_destination=False), BASE)
    assert terms["progress"] == 0.0


def test_success_and_failure_terms():
    _, ok = compute_reward(step(success=True), BASE)
    _, bad = compute_reward(step(failure=True), BASE)
    assert ok["success"] == 10.0
    assert bad["failure"] == -5.0


def test_total_is_sum_of_terms():
    reward, terms = compute_reward(step(success=True, action=np.array([1.0, -1.0])), SMOOTH)
    assert reward == pytest.approx(sum(terms.values()))


def test_baseline_has_no_action_change_penalty():
    _, terms = compute_reward(step(), BASE)
    assert terms["action_change"] == 0.0


def test_smooth_differs_only_by_action_change_penalty():
    s = step(action=np.array([1.0, -1.0]), previous_action=np.array([-1.0, 1.0]))
    base, _ = compute_reward(s, BASE)
    smooth, terms = compute_reward(s, SMOOTH)
    assert terms["action_change"] == pytest.approx(-0.05 * 8.0)
    assert smooth == pytest.approx(base - 0.4)


def test_no_penalty_outside_policy_stages():
    s = step(action=np.zeros(2), previous_action=np.array([1.0, 1.0]), policy_active=False)
    _, terms = compute_reward(s, SMOOTH)
    assert terms["action_change"] == 0.0


def test_phase_bonus_only_when_policy_phase_done():
    config = RewardConfig(variant="baseline", phase_bonus=2.0)
    total, terms = compute_reward(step(phase_done=True), config)
    assert terms["phase"] == 2.0
    assert total == pytest.approx(sum(terms.values()))
    assert compute_reward(step(), config)[1]["phase"] == 0.0
    assert compute_reward(step(phase_done=True), BASE)[1]["phase"] == 0.0

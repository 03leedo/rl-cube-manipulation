import numpy as np
import pytest

from pickplace_sac.reward import RewardConfig, RewardStep, compute_reward


def step(**overrides):
    values = dict(d_before=0.05, d_after=0.04, same_destination=True,
                  action=np.array([1.0, 0.0]), previous_action=np.array([0.0, 0.0]),
                  success=False, failure=False)
    values.update(overrides)
    return RewardStep(**values)


def test_progress_rewards_getting_closer():
    reward, terms = compute_reward(step(), RewardConfig())
    assert terms["progress"] == pytest.approx(10.0 * 0.01)
    assert reward == pytest.approx(0.1)


def test_no_progress_reward_when_destination_changes():
    _, terms = compute_reward(step(d_before=0.0, d_after=0.09, same_destination=False), RewardConfig())
    assert terms["progress"] == 0.0


def test_success_and_failure_terms():
    _, ok = compute_reward(step(success=True), RewardConfig())
    _, bad = compute_reward(step(failure=True), RewardConfig())
    assert ok["success"] == 10.0
    assert bad["failure"] == -5.0


def test_base_has_no_smoothness_penalty():
    _, terms = compute_reward(step(), RewardConfig(kind="base"))
    assert terms["smoothness"] == 0.0


def test_improved_differs_only_by_smoothness_penalty():
    s = step(action=np.array([1.0, -1.0]), previous_action=np.array([-1.0, 1.0]))
    base, _ = compute_reward(s, RewardConfig(kind="base"))
    improved, terms = compute_reward(s, RewardConfig(kind="improved", smooth_lambda=0.05))
    assert terms["smoothness"] == pytest.approx(-0.05 * 8.0)
    assert improved == pytest.approx(base - 0.4)


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        RewardConfig(kind="curriculum")

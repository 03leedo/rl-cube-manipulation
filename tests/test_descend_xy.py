"""하강 SAC의 학습 구간, 기존 정책 보존과 실물 로더 호환성을 오프라인으로 검사한다."""

import math
from hashlib import sha256

import numpy as np
import pytest
import torch

from learning import evaluate
from learning.env import build_observation, load_config, resolve_path
from learning.train_descend_xy import SOURCE, DescentEnv, training_config
from robot import adapter
from robot.control import Phase


@pytest.fixture(scope="module")
def packaged():
    path, cfg = evaluate.load_run("policies/descend_xy_sac")
    return path, cfg, evaluate.load_model(path)


def test_preserves_original_actor_and_routes_only_descent(packaged):
    _, cfg, model = packaged
    original = evaluate.load_sac(resolve_path(SOURCE))
    assert cfg["effective"]["source_sha256"] == sha256(resolve_path(SOURCE).read_bytes()).hexdigest()
    for name, parameter in model.policy.original.named_parameters():
        assert not parameter.requires_grad
        assert torch.equal(parameter, original.actor.state_dict()[name])
    rng = np.random.default_rng(19)
    obs = np.stack([build_observation(phase, rng.uniform(-.01, .01, 2), rng.uniform(-1, 1, 2), cfg)
                    for phase in Phase for _ in range(32)])
    other = obs[:, Phase.ALIGN_DESCEND] == 0
    before = original.predict(obs, deterministic=True)[0]
    after = model.predict(obs, deterministic=True)[0]
    np.testing.assert_array_equal(before[other], after[other])
    assert not np.allclose(before[~other], after[~other])
    weight = model.policy.xy_weight
    assert 0 < weight == cfg["effective"]["xy_weight"] < 1
    with torch.no_grad():
        fine = model.actor(torch.from_numpy(obs), deterministic=True).numpy()
    expected = (1 - weight) * before[~other] + weight * fine[~other]
    np.testing.assert_allclose(after[~other], expected, atol=2e-7)
    assert np.all(np.abs(after) <= 1)
    for row in obs[::32]:
        if not row[Phase.ALIGN_DESCEND]:
            np.testing.assert_array_equal(original.predict(row, deterministic=True)[0],
                                          model.predict(row, deterministic=True)[0])


def test_real_loader_and_same_motion_profile(packaged):
    path, snapshot, model = packaged
    cfg_path = resolve_path("config.yaml")
    base = load_config(cfg_path)
    old = adapter.policy_config(base, cfg_path, resolve_path(SOURCE))
    new = adapter.policy_config(base, cfg_path, path)
    assert old == new
    assert new["control"] == snapshot["control"]
    assert new["control"]["descend_residual_scale_m"] == .002
    assert "descend_residual_scale_m" not in base["control"]
    predict = adapter.load_policy(path, cfg_path, new)
    arm = adapter.Arm(new)
    arm.configure_policy()
    q = arm.ready_goal()
    state = arm.state(adapter.forward_matrix(q[:5])[:3, 3], q,
                      dict(x_m=.3, y_m=.01, yaw_rad=.45))
    ctrl = arm.controller
    ctrl.phase = Phase.ALIGN_DESCEND
    goal = ctrl.goal_xy(state)
    obs = build_observation(ctrl.phase, np.subtract(goal, state.eef_position_m[:2]),
                            ctrl.previous_action_xy, new)
    action = predict(ctrl, state)
    np.testing.assert_array_equal(action, model.predict(obs, deterministic=True)[0])
    cmd, phase = ctrl.update(state, action, .05)
    assert phase == Phase.ALIGN_DESCEND and cmd.policy_used
    delta = np.subtract(cmd.target_position_m[:2], goal)
    np.testing.assert_allclose(delta, .002 * action, atol=1e-10)
    assert max(abs(delta)) <= .002 + 1e-12
    assert cmd.target_position_m[2] == new["control"]["grasp_height_m"]
    assert cmd.gripper_open


@pytest.mark.parametrize("seed", [42, 81])
def test_descent_only_training_includes_the_full_outcome(packaged, seed):
    _, _, model = packaged
    cfg = training_config()
    env = DescentEnv(cfg)
    ticks = []
    env.sim.add_tick_callback(ticks.append)
    try:
        obs, info = env.reset(seed=seed)
        while True:
            assert info["stage"] == "ALIGN_DESCEND" and obs[Phase.ALIGN_DESCEND] == 1
            action = model.predict(obs, deterministic=True)[0]
            reference = env.base.predict(obs, deterministic=True)[0]
            start = len(ticks)
            obs, reward, done, truncated, info = env.step(action)
            assert math.isfinite(reward)
            if done or truncated:
                break
        assert info["termination_reason"] in ("success", "grasp_lost")
        assert "TRANSPORT" in info["stage_entry_times_s"]
        if info["success"]:
            assert info["stage"] == "HOLD"
        i = next(i for i, tick in enumerate(ticks) if tick["stage"] == "CLOSE")
        last = ticks[i-1]
        error_mm = math.dist(last["cube_position_m"][:2], last["eef_position_m"][:2]) * 1000
        assert ticks[i]["reward_terms"]["grasp_center"] == pytest.approx(max(0., 8 - error_mm))
        expected = ticks[start]["reward_terms"]["action_change"] + max(0., 8 - error_mm)
        expected -= cfg["reward"]["original_action_weight"] * np.square(action - reference).sum()
        if not info["success"]:
            expected -= cfg["reward"]["failure_penalty"]
        assert reward == pytest.approx(expected)
    finally:
        env.close()

"""선택적 SAC가 쓰는 관측과 행동 범위, 학습과 평가의 일치성."""

import math

import numpy as np
import pytest
import yaml

from learning import env as sim
from learning import evaluate
from learning.arm import ArmEnv, ArmPolicy
from learning.arm_sac import (FEATURES, OBS_SIZE, YAW_LIMIT, ArmSACPolicy, FeedbackArmEnv,
                              GraspCorrection)
from learning.train_arm_sac import GraspEnv


@pytest.fixture(scope="module")
def frozen():
    path, cfg = evaluate.load_run("policies/arm_rl_yaw", "best")
    return ArmPolicy.load(path), cfg


class Actor:
    def __init__(self, values):
        self.values = iter(values)
        self.inputs = []

    def predict(self, obs, deterministic=True):
        assert deterministic
        self.inputs.append(obs.copy())
        return np.array([next(self.values)], dtype=np.float32), None


def test_routing_uses_learned_grip_and_preserves_all_other_actions():
    weights = np.zeros((6, 12))
    weights[:, 7] = [1, 1, -1, -1, 1, 1]
    weights[:, 5] = .1
    base = ArmPolicy(weights, 3)
    actor = Actor([2., -.5])
    policy = ArmSACPolicy(base, actor)
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    for tick in range(18):
        obs[6] = tick
        expected = base.predict(obs[:7])[0]
        action, _ = policy.predict(obs)
        if 3 <= tick < 9:
            expected[4] += YAW_LIMIT * (1. if tick < 6 else -.5)
        np.testing.assert_allclose(action, expected, atol=1e-7)
        obs[-1] = action[4]
    assert [i[-1] for i in actor.inputs] == [1., -1.]
    assert all(i.shape == (FEATURES,) for i in actor.inputs)
    with pytest.raises(ValueError):
        GraspCorrection(ArmPolicy(np.zeros((2, 8)), 3))
    with pytest.raises(ValueError):
        policy.predict(np.zeros(7))
    obs[6] = 3
    for bad in ([np.nan], [np.inf], [1, 2]):
        with pytest.raises(ValueError):
            policy.grasp.apply(obs, bad)
    obs[6], obs[-1] = 4, -1.
    assert policy.predict(obs)[0][4] == pytest.approx(.1 - YAW_LIMIT)


def test_reject_mismatched_sac_metadata(tmp_path, monkeypatch):
    _, cfg = evaluate.load_run("policies/arm_rl_sac")
    cfg["effective"]["sac_action_size"] = 2
    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path)
    run = tmp_path / "wrong_shape"
    run.mkdir()
    (run / "policy_final.arm.zip").touch()
    (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="grasp SAC config"):
        evaluate.load_run(run.name)
    with pytest.raises(SystemExit, match="policy_best"):
        evaluate.load_run(run.name, "best")


def test_zero_correction_replays_frozen_physics_and_uses_seen_cube(frozen):
    base, cfg = frozen
    actor = Actor([0., 0.])
    policy = ArmSACPolicy(base, actor)
    env, ref = FeedbackArmEnv(config=cfg), ArmEnv(config=cfg)
    try:
        ref_obs, _ = ref.reset(seed=1327)
        obs, _ = env.reset(seed=1327)
        assert env.observation_space.contains(obs)
        xyz, yaw = env._measured["seen_cube"]
        env._measured["seen_cube"] = (xyz + [env.max_eef_step, 0., 0.], yaw + .1)
        changed = env._observation()
        assert changed[:7] == pytest.approx(obs[:7])
        assert changed[7] - obs[7] == pytest.approx(1., abs=1e-6)
        assert sim.wrap_angle(changed[9] - obs[9], math.pi / 2) == pytest.approx(.1, abs=1e-6)
        env._measured["seen_cube"] = (xyz, yaw)
        for _ in range(65):
            action = policy.predict(obs)[0]
            reference = base.predict(ref_obs)[0]
            np.testing.assert_array_equal(action, reference)
            obs, *_ = env.step(action)
            ref_obs, *_ = ref.step(reference)
        assert len(actor.inputs) == 2
        np.testing.assert_array_equal(env.data.qpos, ref.data.qpos)
    finally:
        env.close()
        ref.close()


def test_training_and_evaluation_apply_identical_actions(frozen):
    base, config = frozen
    training = GraspEnv(config, base)
    feedback = FeedbackArmEnv(config=config)
    actor = Actor([.25, -.125])
    policy = ArmSACPolicy(base, actor)
    try:
        first, _ = training.reset(seed=91)
        feedback.observation_noise = training.env.observation_noise
        obs, _ = feedback.reset(seed=int(training.env.np_random_seed))
        second, _, done, _, _ = training.step(np.array([.25]))
        assert not done
        _, _, done, _, info = training.step(np.array([-.125]))
        assert done and info["ticks"] == training.grasp.release + 2 * training.grasp.width
        for _ in range(info["ticks"]):
            obs, *_ = feedback.step(policy.predict(obs)[0])
        np.testing.assert_array_equal(actor.inputs, [first, second])
        np.testing.assert_array_equal(feedback.data.qpos, training.env.data.qpos)
        with pytest.raises(RuntimeError):
            training.step(np.array([0.]))
    finally:
        feedback.close()
        training.close()


def test_packaged_grasp_sac_keeps_base_and_rejects_real_adapter(frozen, monkeypatch):
    from robot.adapter import load_policy

    base, _ = frozen
    path, cfg = evaluate.load_run("policies/arm_rl_sac")
    model = evaluate.load_model(path)
    g = model.grasp
    np.testing.assert_array_equal(base.weights, g.base.weights)
    assert base.yaw_center == g.base.yaw_center and base.ticks_per_bin == g.width
    assert cfg["effective"]["decision_ticks"] == [g.start, g.start + g.width]
    monkeypatch.setattr(sim, "PhaseController", lambda *_: pytest.fail("used phase controller"))
    env = evaluate.make_env(cfg, cfg["effective"]["variant"])
    try:
        info, _ = evaluate.run_trial(env, model, 0)
        assert info["success"] and info["lifted"] and info["bottom_inside"]
        assert info["hold_elapsed_s"] >= env.success_config.hold_seconds - 1e-9
    finally:
        env.close()
    with pytest.raises(ValueError, match="policy config mismatch"):
        load_policy(path, sim.REPO_ROOT / "config.yaml", sim.load_config())

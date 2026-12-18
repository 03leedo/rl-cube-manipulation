"""기존 제어기 시범과 단일 SAC 정책 사이의 데이터 계약."""
from io import BytesIO

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import SAC

from learning.env import load_config
from learning.single_demo import collect_demos, pretrain_actor
from learning.single_env import SinglePolicyEnv
from robot.single import ACTION_SIZE, OBS_SIZE


@pytest.mark.slow
@pytest.mark.parametrize("teacher_path", [None, "policies/descend_ftpc_n_s12/policy.zip"])
def test_successful_demos_replay_without_teacher(teacher_path):
    config = load_config()
    seed = 10015
    obs, actions = collect_demos(config, episodes=1, seed=seed, teacher_path=teacher_path)
    assert obs.shape == (len(actions), OBS_SIZE)
    assert actions.shape[1] == ACTION_SIZE
    assert obs.dtype == actions.dtype == np.float32
    assert np.isfinite(obs).all() and np.isfinite(actions).all()
    assert np.all(np.abs(actions) <= 1)
    assert np.all(np.linalg.norm(actions[:, :3], axis=1) <= 1 + 1e-6)
    assert actions[:, 2].min() < -0.5 and actions[:, 2].max() > 0.5
    assert np.abs(actions[:, 3]).max() > 0.1
    assert actions[0, 4] == actions[-1, 4] == 1 and actions[:, 4].min() == -1

    # 매크로 스텝 중간 누락이나 관측 한 틱 밀림이 있으면 재생할 때 어긋난다.
    env = SinglePolicyEnv(config=config)
    try:
        current, _ = env.reset(seed=seed)
        events = dict.fromkeys(("grasp", "lift", "carry", "place", "success"), 0)
        for expected, action in zip(obs, actions):
            np.testing.assert_allclose(current, expected, atol=1e-6)
            current, _, terminated, truncated, info = env.step(action)
            for name in events:
                events[name] += int(info["reward_terms"][name] > 0)
        assert terminated and not truncated and info["success"]
        assert all(count == 1 for count in events.values()), events
        assert info["elapsed_s"] == pytest.approx(len(actions) * env.dt)
    finally:
        env.close()


@pytest.mark.slow
def test_failed_rollouts_are_excluded():
    config = load_config()
    config["task"].update(time_limit_s=0.1, hold_time_s=0.05)
    with pytest.raises(RuntimeError, match="0/1 successful demos"):
        collect_demos(config, episodes=1, seed=10321)


class _ActorTestEnv(gym.Env):
    """MuJoCo 없이 SAC 학습과 저장·복원만 검증한다."""
    observation_space = gym.spaces.Box(-1, 1, shape=(OBS_SIZE,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(ACTION_SIZE,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(OBS_SIZE, np.float32), {}

    def step(self, action):
        return np.zeros(OBS_SIZE, np.float32), 0.0, False, False, {}


def test_pretraining_fits_sac_and_allows_further_learning():
    env = _ActorTestEnv()
    try:
        model = SAC("MlpPolicy", env, seed=7, device="cpu", learning_starts=1,
                    buffer_size=16, batch_size=2, policy_kwargs={"net_arch": [32, 32]})
        rng = np.random.default_rng(42)
        obs = rng.uniform(-1, 1, size=(64, OBS_SIZE)).astype(np.float32)
        actions = np.tanh(obs[:, :ACTION_SIZE])
        with pytest.raises(ValueError, match="paired"):
            pretrain_actor(model, obs, actions[:, :2], epochs=1, seed=42)
        stats = pretrain_actor(model, obs, actions, epochs=12, seed=42)
        assert stats["samples"] == len(obs)
        assert stats["final_mse"] < stats["initial_mse"]
        output, _ = model.predict(obs, deterministic=True)
        assert np.mean((output - actions)**2) == pytest.approx(stats["final_mse"])
        assert model.num_timesteps == 0 and model.replay_buffer.size() == 0

        stream = BytesIO()
        model.save(stream)
        stream.seek(0)
        restored = SAC.load(stream, env=env, device="cpu")
        np.testing.assert_allclose(restored.predict(obs, deterministic=True)[0], output)
        restored.learn(total_timesteps=3)
        assert restored.num_timesteps == 3 and restored._n_updates > 0
    finally:
        env.close()

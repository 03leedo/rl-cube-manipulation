"""#73 시연 데이터를 리플레이 버퍼에 넣기."""
import copy, math
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from learning.demo import fill_replay_buffer


def test_demo_fills_replay_buffer_and_teacher_can_grasp():
    cfg = copy.deepcopy(load_config("config.yaml"))
    cfg["control"].update({"policy_mode": "full", "action_size": 6, "policy_yaw_scale_rad": math.pi / 4,
                           "full_goal_above_cube": True})
    cfg["observation"].update({"version": "g15_full_v2", "size": 24})
    env = PickPlaceEnv(config=cfg)
    model = SAC("MlpPolicy", env, buffer_size=10000, learning_starts=0, verbose=0)
    try:
        summary = fill_replay_buffer(model, env, 3, seed0=0)
        assert summary["transitions"] == model.replay_buffer.size() > 0
        assert sum(summary["outcomes"].values()) == 3
        assert summary["outcomes"].get("success", 0) >= 1
    finally:
        env.close()



def test_fill_replay_buffer_with_teacher_policy_success_only():
    import numpy as np
    from learning.demo import fill_replay_buffer

    class Buf:
        def __init__(self): self.n = 0
        def add(self, *a): self.n += 1

    class Model:
        replay_buffer = Buf()

    class Teacher:
        def predict(self, obs, deterministic=True): return np.zeros(2, np.float32), None

    class Env:
        unwrapped = None
        def __init__(self): self.k = 0; self.seed = 0
        def reset(self, seed=None): self.seed = seed; self.k = 0; return np.zeros(3, np.float32), {}
        def step(self, a):
            self.k += 1; done = self.k >= 3
            return np.zeros(3, np.float32), 1.0, done, False, {"success": self.seed % 2 == 0, "termination_reason": "x"}

    m = Model()
    out = fill_replay_buffer(m, Env(), 4, seed0=0, teacher_policy=Teacher(), noise_std=0.1, success_only=True)
    assert out["episodes"] == 4 and out["transitions"] == 6 and m.replay_buffer.n == 6

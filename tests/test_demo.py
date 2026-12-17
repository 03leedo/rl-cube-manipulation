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

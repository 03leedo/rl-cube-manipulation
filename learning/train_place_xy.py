"""잡기까지는 동결된 실물용 모델로 실행하고 내려놓기(LOWER_RELEASE) XY만 SAC로 학습한다.

준비 자세, 접근, 하강(잡기 SAC), 닫기·들기, 운반, 집게를 여는 조건과 후퇴·유지,
관절·작업공간 제한은 기존 그대로다. 새 actor는 내려가는 동안의 XY 잔차만 정한다.
"""

import argparse
from functools import partial
from hashlib import sha256

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from learning.descend_xy import FineXY
from learning.env import (ENVIRONMENT_VERSION, ObservationNoise, PickPlaceEnv,
                          load_config, resolve_path, save_resolved)
from learning.grasp_place import GraspPlacePolicy
from learning.train import package_versions
from robot.control import Phase


SOURCE = "policies/descend_xy_sac/policy_final.zip"
PLACE_RESIDUAL_M = 0.004   # 내려놓는 XY를 기존 목표점에서 최대 ±4 mm 옮긴다


def training_config():
    original = load_config(resolve_path(SOURCE).with_name("config_resolved.yaml"))
    cfg = {k: original[k] for k in ("task", "model", "observation", "control", "reward")}
    phases = list(cfg["control"]["policy_phases"])
    cfg["control"]["policy_phases"] = [p.name for p in Phase if p.name in phases + ["LOWER_RELEASE"]]
    cfg["control"]["place_residual_scale_m"] = PLACE_RESIDUAL_M
    cfg["training"] = {
        "algorithm": "SAC", "policy": "GraspPlacePolicy", "net_arch": [128, 128],
        "learning_rate": 0.0005, "learning_starts": 512, "buffer_size": 30000,
        "batch_size": 128, "gamma": 0.95, "tau": 0.01, "ent_coef": "auto_0.1",
        "clean_probability": 0.5,
        "observation_noise": load_config(resolve_path("policies/descend_ftpc_n_s12/config_resolved.yaml"))
        ["training"]["observation_noise"],
        # 실물 작업면 마찰을 모르므로 놓을 때 미끄러짐이 달라지는 경우까지 학습한다
        "friction_scale_range": [0.7, 1.3],
    }
    # 회차 끝 보상: 성공 10점, 큐브 중심이 목표 중심에서 1 mm 멀어질 때마다 0.4점 감점,
    # 실패 5점 감점. 잔차는 필요할 때만 쓰도록 크기에 비용을 준다.
    cfg["reward"].update(success_bonus=10.0, failure_penalty=5.0, place_distance_per_mm=0.4,
                         residual_weight=0.05, action_change_weight=0.05)
    return cfg


class PlaceEnv(gym.Env):
    """한 회차 = 내려놓기 단계. 그 전과 후는 동결된 모델과 규칙 제어기가 진행한다."""

    def __init__(self, config):
        torch.set_num_threads(1)
        self.sim = PickPlaceEnv(config=config, variant="smooth")
        self.base = SAC.load(resolve_path(SOURCE), device="cpu")
        self.observation_space = self.sim.observation_space
        self.action_space = self.sim.action_space
        self.noise = self.sim.observation_noise
        self.clean_probability = config["training"]["clean_probability"]
        self.reward = config["reward"]
        self.goal = np.asarray(config["task"]["goal_center_xy_m"], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        sim = self.sim
        for _ in range(10):
            clean = self.np_random.random() < self.clean_probability
            sim.observation_noise = ObservationNoise() if clean else self.noise
            obs, info = sim.reset(seed=int(self.np_random.integers(100_000, 2**31)), options=options)
            done = truncated = False
            while sim.controller.phase != Phase.LOWER_RELEASE and not (done or truncated):
                obs, _, done, truncated, info = sim.step(self.base.predict(obs, deterministic=True)[0])
            if not (done or truncated) and sim.controller.policy_active:
                self.obs, self.previous = obs, np.zeros(2)
                return obs, info
        raise RuntimeError("기존 정책으로 내려놓기 단계에 도달하지 못했습니다.")

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # 집게를 여는 틱부터 끝까지는 규칙 제어기가 진행하고 결과를 이 행동에 귀속한다.
        obs, _, done, truncated, info = self.sim.step(action)
        r = self.reward
        reward = -r["residual_weight"] * float(np.square(action).sum())
        reward -= r["action_change_weight"] * float(np.square(action - self.previous).sum())
        self.previous = action
        if done or truncated:
            distance_mm = float(np.linalg.norm(np.asarray(info["cube_position_m"][:2]) - self.goal)) * 1000
            reward += r["success_bonus"] if info["success"] else -r["failure_penalty"]
            reward -= r["place_distance_per_mm"] * min(distance_mm, 25.0)
        self.obs = obs
        return obs, reward, done, truncated, info

    def close(self):
        self.sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    cfg = training_config()
    hp = cfg["training"]
    if args.workers < 1 or args.steps <= hp["learning_starts"] or args.steps % args.workers:
        parser.error("steps must exceed warm-up and be a multiple of workers")
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = resolve_path(SOURCE)
    save_resolved(cfg, out, dict(
        variant="smooth", algorithm="SAC", train_phase="LOWER_RELEASE",
        source_policy=SOURCE, source_sha256=sha256(source.read_bytes()).hexdigest(),
        environment_version=ENVIRONMENT_VERSION, observation_version=cfg["observation"]["version"],
        seed=args.seed, steps=args.steps, workers=args.workers, device="cpu", threads=1,
        gradient_steps=args.workers, packages=package_versions()))
    factories = [partial(PlaceEnv, cfg) for _ in range(args.workers)]
    env = (SubprocVecEnv(factories, start_method="spawn") if args.workers > 1
           else DummyVecEnv(factories))
    try:
        kwargs = {k: hp[k] for k in ("learning_rate", "learning_starts", "buffer_size",
                                      "batch_size", "gamma", "tau", "ent_coef")}
        model = SAC(GraspPlacePolicy, env, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs=dict(net_arch=hp["net_arch"], features_extractor_class=FineXY),
                    gradient_steps=args.workers, **kwargs)
        model.policy.load_frozen(SAC.load(source, device="cpu").policy)
        model.policy_kwargs["xy_weight"] = model.policy.xy_weight
        callback = CheckpointCallback(max(1, 2048 // args.workers), str(out / "checkpoints"))
        model.learn(args.steps, callback=callback, log_interval=64)
        model.save(out / "policy_final.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()

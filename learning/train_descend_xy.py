"""기존 접근으로 만든 MuJoCo 상태에서 하강 동안의 XY 보정만 SAC로 학습한다."""

import argparse
from copy import copy
from functools import partial
from hashlib import sha256

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from learning.descend_xy import DescendXYPolicy, FineXY
from learning.env import (ENVIRONMENT_VERSION, ObservationNoise, PickPlaceEnv,
                          load_config, resolve_path, save_resolved)
from learning.train import package_versions
from robot.control import Phase


SOURCE = "policies/descend_ftpc_n_s12/policy.zip"


def training_config():
    original = load_config(resolve_path(SOURCE).with_name("config_resolved.yaml"))
    cfg = {k: original[k] for k in ("task", "model", "observation", "control", "reward")}
    cfg["training"] = {
        "algorithm": "SAC", "policy": "DescendXYPolicy", "net_arch": [128, 128],
        "learning_rate": 0.0005, "learning_starts": 512, "buffer_size": 30000,
        "batch_size": 128, "gamma": 0.95, "tau": 0.01, "ent_coef": "auto_0.1",
        "clean_probability": 0.5, "observation_noise": original["training"]["observation_noise"],
    }
    # 1 mm당 1점. 기존 환경에서 CLOSE 전환 직전의 참값으로 계산한다.
    cfg["reward"].update(grasp_center_weight=8.0, grasp_center_scale_m=0.008,
                         phase_bonus=0.0, failure_penalty=5.0, progress_weight=0.0,
                         place_center_weight=0.0, success_bonus=0.0,
                         original_action_weight=0.85)
    return cfg


class DescentEnv(gym.Env):
    """접근·운반은 동결된 모델로 실행하고 최종 결과를 마지막 하강 행동에 반영한다."""

    def __init__(self, config):
        torch.set_num_threads(1)
        self.sim = PickPlaceEnv(config=config, variant="smooth")
        self.base = SAC.load(resolve_path(SOURCE), device="cpu")
        self.observation_space = self.sim.observation_space
        self.action_space = self.sim.action_space
        self.noise = self.sim.observation_noise
        self.clean_probability = config["training"]["clean_probability"]
        self.anchor_weight = config["reward"]["original_action_weight"]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        sim = self.sim
        for _ in range(10):
            clean = self.np_random.random() < self.clean_probability
            sim.observation_noise = ObservationNoise() if clean else self.noise
            obs, info = sim.reset(seed=int(self.np_random.integers(100_000, 2**31)), options=options)
            while sim.controller.phase == Phase.APPROACH and not sim.controller.done:
                obs, _, done, truncated, info = sim.step(self.base.predict(obs, deterministic=True)[0])
                if done or truncated:
                    break
            if info["stage"] == "ALIGN_DESCEND" and not info["termination_reason"]:
                self.obs = obs
                return obs, info
        raise RuntimeError("기존 정책으로 하강에 진입하지 못했습니다.")

    def step(self, action):
        sim = self.sim
        reference = self.base.predict(self.obs, deterministic=True)[0]
        obs, reward, done, truncated, info = sim.step(action)
        reward -= self.anchor_weight * float(np.square(action - reference).sum())
        if not (done or truncated) and sim.controller.phase == Phase.ALIGN_DESCEND:
            # 닫기 전환 틱은 action을 무시한다. 복사한 제어기로 전환 여부만 확인하고
            # 전환과 자동 CLOSE/LIFT 보상까지 마지막 유효 XY 행동에 귀속한다.
            preview = copy(sim.controller)
            state = sim._controller_state(sim._measured)
            _, phase = preview.update(state, (0., 0.), sim.data.time - sim._last_update_time)
            if phase == Phase.CLOSE:
                obs, extra, done, truncated, info = sim.step((0., 0.))
                reward += extra
        # 운반 중 낙하나 놓기 실패를 반영하되 동결된 운반 행동은 replay buffer에 넣지 않는다.
        while not (done or truncated) and sim.controller.phase == Phase.TRANSPORT:
            obs, _, done, truncated, info = sim.step(self.base.predict(obs, deterministic=True)[0])
            if (done or truncated) and not info["success"]:
                reward -= sim.reward_config.failure_penalty
        self.obs = obs
        return obs, reward, done, truncated, info

    def close(self):
        self.sim.close()


def export(checkpoint, out, weight):
    """학습 중에는 새 actor를 단독 탐색시키고 검증용 혼합 비율은 내보낼 때만 적용한다."""
    path = resolve_path(checkpoint)
    run = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    cfg = load_config(run / "config_resolved.yaml")
    cfg.pop("_source")
    model = SAC.load(path, device="cpu")
    if not isinstance(model.policy, DescendXYPolicy) or not 0 < weight <= 1:
        raise ValueError("expected a descent SAC and a weight in (0, 1]")
    model.policy_kwargs["xy_weight"] = model.policy.xy_weight = weight
    cfg["effective"].update(steps=model.num_timesteps, updates=model._n_updates,
                            xy_weight=weight, checkpoint=path.name)
    out.mkdir(parents=True, exist_ok=False)
    model.save(out / "policy_final.zip")
    save_resolved(cfg, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--export", help="학습 대신 지정한 체크포인트로 실행용 SAC를 저장")
    parser.add_argument("--xy-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.export:
        return export(args.export, resolve_path(args.output), args.xy_weight)
    if args.xy_weight != 1:
        parser.error("--xy-weight requires --export")
    cfg = training_config()
    hp = cfg["training"]
    if args.workers < 1 or args.steps <= hp["learning_starts"] or args.steps % args.workers:
        parser.error("steps must exceed warm-up and be a multiple of workers")
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = resolve_path(SOURCE)
    save_resolved(cfg, out, dict(
        variant="smooth", algorithm="SAC", train_phase="ALIGN_DESCEND",
        source_policy=SOURCE, source_sha256=sha256(source.read_bytes()).hexdigest(),
        environment_version=ENVIRONMENT_VERSION, observation_version=cfg["observation"]["version"],
        seed=args.seed, steps=args.steps, workers=args.workers, device="cpu", threads=1,
        gradient_steps=args.workers, packages=package_versions()))
    factories = [partial(DescentEnv, cfg) for _ in range(args.workers)]
    env = (SubprocVecEnv(factories, start_method="spawn") if args.workers > 1
           else DummyVecEnv(factories))
    try:
        kwargs = {k: hp[k] for k in ("learning_rate", "learning_starts", "buffer_size",
                                      "batch_size", "gamma", "tau", "ent_coef")}
        model = SAC(DescendXYPolicy, env, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs=dict(net_arch=hp["net_arch"], features_extractor_class=FineXY),
                    gradient_steps=args.workers, **kwargs)
        model.policy.original.load_state_dict(SAC.load(source, device="cpu").actor.state_dict())
        callback = CheckpointCallback(max(1, 2048 // args.workers), str(out / "checkpoints"))
        model.learn(args.steps, callback=callback, log_interval=128)
        model.save(out / "policy_final.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()

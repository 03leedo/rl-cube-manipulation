"""이미 학습한 팔의 동작을 고정하고 집기 전후의 yaw 잔차를 SAC로 학습한다."""

from __future__ import annotations

import argparse
import csv
import math
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np

from learning.arm import ArmPolicy, arm_config
from learning.arm_sac import (FEATURES, OBS_SIZE, OBS_VERSION, VARIANT, VERSION, YAW_LIMIT,
                              FeedbackArmEnv, GraspCorrection)
from learning.env import ObservationNoise, REPO_ROOT, save_resolved
from learning.evaluate import load_run


class GraspEnv(gym.Env):
    """한 회차에 두 번 결정한다. 두 번째 결정의 보상은 이후의 운반과 놓기까지 반영한다."""

    def __init__(self, config, base):
        self.env = FeedbackArmEnv(config=config)
        self.grasp = GraspCorrection(base)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (FEATURES,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)

    def _advance(self, stop, correction=None):
        while self.env._ticks < stop and not self.env._done:
            action = self.grasp.apply(self.obs, correction)
            self.obs, *_ = self.env.step(action)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.env.observation_noise = (ObservationNoise(.001, .00034, math.radians(1.95))
                                      if self.np_random.random() < .5 else ObservationNoise())
        self.obs, _ = self.env.reset(seed=int(self.np_random.integers(10000, 2**31)))
        self._advance(self.grasp.start)
        if self.env._done:
            raise RuntimeError("frozen policy terminated before the first SAC decision")
        self.finished = False
        return self.grasp.features(self.obs), {}

    def step(self, action):
        if self.finished:
            raise RuntimeError("reset before stepping a finished grasp")
        g = self.grasp
        self._advance(self.env._ticks + g.width, action)
        self.finished = self.env._done or self.env._ticks >= g.stop
        reward = -.35 * float(action[0])**2
        info = {}
        if self.finished:
            # 두 구간 후까지 물리로 진행한다. 정식 평가는 2초 연속 유지와 30초 제한을 모두 검사한다.
            self._advance(g.release + 2 * g.width)
            m = self.env._measured
            status = m["status"]
            distance = math.dist(m["pose"].center[:2], self.env.goal)
            placed = self.env._success or (not self.env._done and status.lifted and status.released
                                           and status.supported and status.bottom_inside)
            reward += 2. * status.lifted + 2. * placed - min(3., 200 * distance)
            info = dict(placed=int(placed), lifted=int(status.lifted), ticks=self.env._ticks)
        return g.features(self.obs), reward, self.finished, False, info

    def close(self):
        self.env.close()


def train(args, base, cfg, out):
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv

    torch.set_num_threads(1)
    start = time.monotonic()
    vec = SubprocVecEnv([partial(GraspEnv, cfg, base)] * args.workers, start_method="spawn")
    try:
        model = SAC("MlpPolicy", vec, device="cpu", seed=args.seed, policy_kwargs=dict(net_arch=[64, 64]),
                    gamma=.95, learning_rate=.0007, buffer_size=20000, batch_size=128,
                    learning_starts=256, train_freq=1, gradient_steps=args.workers, ent_coef="auto_0.15")
        # 평가 시 별도 원본 파일이 필요 없도록 비학습 계수도 SAC 파일에 저장한다.
        model.frozen_arm = dict(version=VERSION, yaw_limit_rad=YAW_LIMIT, weights=base.weights.tolist(),
                                ticks_per_bin=base.ticks_per_bin, yaw_center=base.yaw_center)
        with (out / "training_log.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["episodes", "sac_steps", "physics_ticks", "batch_size", "lifted", "placed", "wall_s"])

            class Log(BaseCallback):
                episodes = ticks = count = lifted = placed = 0

                def _on_step(self):
                    for info in self.locals["infos"]:
                        if "placed" in info:
                            self.episodes += 1
                            self.ticks += info["ticks"]
                            self.count += 1
                            self.lifted += info["lifted"]
                            self.placed += info["placed"]
                    if self.count >= 128 or self.episodes == args.episodes:
                        row = [self.episodes, self.num_timesteps, self.ticks, self.count, self.lifted,
                               self.placed, round(time.monotonic() - start, 2)]
                        writer.writerow(row)
                        stream.flush()
                        print(f"episodes={self.episodes} placed={self.placed}/{self.count} wall={row[-1]}s", flush=True)
                        self.count = self.lifted = self.placed = 0
                    return True

            model.learn(total_timesteps=2 * args.episodes, callback=Log())
        model.save(out / "policy_final.arm.zip")
    finally:
        vec.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--base", default="policies/arm_rl_yaw")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=211)
    args = parser.parse_args(argv)
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name == "..":
        parser.error("use a new run name")
    if args.workers < 1 or args.episodes <= 128 or args.episodes % args.workers:
        parser.error("episodes must exceed 128 and be divisible by a positive worker count")
    path, source = load_run(args.base, "best")
    if source["effective"]["variant"] != "arm":
        parser.error("--base requires a six-dimensional arm policy")
    base = ArmPolicy.load(path)
    grasp = GraspCorrection(base)
    cfg = arm_config(source)
    cfg["training"]["algorithm"] = "SAC"
    cfg["observation"] = dict(version=OBS_VERSION, size=OBS_SIZE)
    out = REPO_ROOT / "runs" / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    save_resolved(cfg, out, dict(variant=VARIANT, algorithm="SAC", environment_version=VERSION,
                                 observation_version=OBS_VERSION, observation_size=OBS_SIZE, action_size=6,
                                 sac_features=FEATURES, sac_action_size=1, yaw_limit_rad=YAW_LIMIT,
                                 decision_ticks=list(grasp.decision_ticks), **vars(args)))
    train(args, base, cfg, out)


if __name__ == "__main__":
    main()

"""XYZ SAC 2단계: 시연으로 초기화한 actor(동결) 위에 SAC 잔차 actor를 학습한다.

train_full.py로 만든 행동 복제(+DAgger) actor를 그대로 SAC로 이어 학습하면 성공률이 0까지
떨어졌다가 일부만 회복했다(XYZ 85 → 0~18/100). 그래서 grasp_place_sac과 같은 방식으로
처음 actor는 동결하고, 새 SAC actor가 그 위에 더할 잔차만 학습한다.

    행동 = clip(초기 actor(obs) + RESIDUAL × SAC actor(obs), -1, 1)

학습할 때는 환경이 초기 actor를 실행하고 SAC는 잔차만 본다(critic도 잔차로 학습).
끝나면 두 actor를 ResidualFullPolicy 하나로 묶어 저장하므로 실물 어댑터는 SAC.load와
predict만 쓴다. 관측·행동 크기는 그대로다.
"""

import argparse
import shutil
from functools import partial

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.sac.policies import SACPolicy

from learning.env import load_config, resolve_path, save_resolved
from learning.full_env import ENV_VERSION, FullEnv
from learning.train import package_versions

RESIDUAL = 0.3


class ResidualFullPolicy(SACPolicy):
    """base(동결) + residual × actor. 학습 뒤 배포용으로만 쓴다."""

    def __init__(self, *args, residual=RESIDUAL, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual = float(residual)
        self.base = self.make_actor(FlattenExtractor(self.observation_space))
        self.base.requires_grad_(False)
        self.base.eval()

    def _predict(self, observation, deterministic=False):
        base = self.base(observation, True)
        return torch.clamp(base + self.residual * self.actor(observation, deterministic), -1.0, 1.0)


class ResidualEnv(FullEnv):
    def __init__(self, config, base_path):
        super().__init__(config=config)
        torch.set_num_threads(1)
        self.base = SAC.load(base_path, device="cpu").policy

    def _base_action(self, obs):
        with torch.no_grad():
            return self.base._predict(torch.as_tensor(obs)[None], True)[0].numpy()

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._obs = obs
        return obs, info

    def step(self, residual):
        action = np.clip(self._base_action(self._obs) + RESIDUAL * np.asarray(residual), -1.0, 1.0)
        obs, reward, done, truncated, info = super().step(action)
        self._obs = obs
        return obs, reward, done, truncated, info


def package(residual_path, base_path, cfg, out):
    """잔차 SAC와 동결 base를 ResidualFullPolicy 하나로 묶어 저장한다 (실물 어댑터는 이 파일만 읽는다)."""
    residual = SAC.load(residual_path, device="cpu")
    base = SAC.load(base_path, device="cpu").policy
    env = DummyVecEnv([partial(FullEnv, cfg)])
    try:
        combined = SAC(ResidualFullPolicy, env, device="cpu",
                       policy_kwargs=dict(net_arch=[256, 256], residual=RESIDUAL))
        for name in ("actor", "critic", "critic_target"):
            getattr(combined.policy, name).load_state_dict(getattr(residual.policy, name).state_dict())
        combined.policy.base.load_state_dict(base.actor.state_dict())
        combined.save(out, exclude=["replay_buffer"])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="train_full.py의 policy_bc.zip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--package", help="학습한 잔차 zip을 묶어 --output 파일로 저장만 한다")
    args = parser.parse_args()
    base_path = resolve_path(args.base)
    cfg = load_config(base_path.with_name("config_resolved.yaml"))
    if args.package:
        package(resolve_path(args.package), base_path, cfg, resolve_path(args.output))
        return
    hp = dict(algorithm="SAC", policy="ResidualFullPolicy", residual=RESIDUAL, net_arch=[256, 256],
              learning_rate=3e-4, buffer_size=1_000_000, batch_size=256, gamma=0.98, tau=0.005,
              ent_coef="auto", learning_starts=2_000)
    cfg["training"].update(hp)
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(base_path, out / "policy_base.zip")
    save_resolved(cfg, out, dict(algorithm="SAC", init="frozen_bc_plus_residual", base=str(args.base),
                                 environment_version=ENV_VERSION, seed=args.seed, steps=args.steps,
                                 workers=args.workers, packages=package_versions()))
    torch.set_num_threads(4)
    factories = [partial(ResidualEnv, cfg, str(base_path)) for _ in range(args.workers)]
    env = SubprocVecEnv(factories, start_method="spawn") if args.workers > 1 else DummyVecEnv(factories)
    try:
        model = SAC("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs=dict(net_arch=hp["net_arch"]), gradient_steps=args.workers,
                    **{k: hp[k] for k in ("learning_rate", "buffer_size", "batch_size", "gamma", "tau",
                                          "ent_coef", "learning_starts")})
        model.set_logger(configure(str(out / "log"), ["stdout", "csv"]))
        model.learn(args.steps, callback=CheckpointCallback(max(1, 10_000 // args.workers),
                                                            str(out / "residual_checkpoints")),
                    log_interval=50)
        model.save(out / "residual_final.zip")
    finally:
        env.close()
    package(out / "residual_final.zip", base_path, cfg, out / "policy_final.zip")


if __name__ == "__main__":
    main()

"""Fine-tune a single five-output actor with SAC. No second actor at inference."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from learning.env import load_config, resolve_path, save_resolved
from learning.full_env import FullEnv, ENV_VERSION
from learning.train import package_versions
from learning.train_full import DemoRegularizedSAC, collect, fill_buffer, sample_weights


class DirectSAC(DemoRegularizedSAC):
    """Keep the pretrained actor's step size independent of the new critics."""
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        for group in self.actor.optimizer.param_groups:
            group["lr"] = self.actor_lr
        self.logger.record("train/actor_lr", self.actor_lr)

    def warm_critic(self, steps, batch_size):
        """actor를 고정하고 critic만 먼저 학습한다. 예열 없는 critic은 actor를 무너뜨렸다 (12/18)."""
        keep, optimizer = copy.deepcopy(self.actor.state_dict()), copy.deepcopy(self.actor.optimizer.state_dict())
        lr, self.actor_lr, weight, self.bc_weight = self.actor_lr, 0.0, self.bc_weight, 0.0
        self.train(steps, batch_size)
        self.actor.load_state_dict(keep)
        self.actor.optimizer.load_state_dict(optimizer)
        self.actor_lr, self.bc_weight = lr, weight


class SaveAfterUpdate(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.model.interval == 0:
            path = Path(self.logger.dir).parent / f"policy_{self.num_timesteps}.zip"
            self.model.save(path, exclude=["demos"])
            print(f"Saved {path} ({self.model._n_updates} SAC updates)", flush=True)


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="runs/xyz5_bc/policy_bc.zip")
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--interval", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--actor-lr", type=float, default=2e-6)
    ap.add_argument("--demo-episodes", type=int, default=96)
    ap.add_argument("--critic-warmup", type=int, default=0)
    ap.add_argument("--bc-weight", type=float, default=0.0, help="시연 쪽으로 당기는 항 (0이면 없음)")
    args = ap.parse_args()
    n = args.workers
    if (min(n, args.steps, args.interval, args.actor_lr) <= 0 or args.demo_episodes < n
            or args.interval % n or args.steps % n):
        ap.error("Use positive step counts divisible by workers and at least one demo per worker")
    torch.set_num_threads(1)
    init = resolve_path(args.init)
    cfg = load_config(init.with_name("config_resolved.yaml"))
    if cfg["control"]["action_size"] != 5 or cfg["observation"]["size"] not in (28, 31, 34):
        raise ValueError("Expected a 5-action XYZ5 checkpoint")
    source = SAC.load(init, device="cpu")
    if hasattr(source.policy, "base") or source.action_space.shape != (5,):
        raise ValueError("Expected a single actor")
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    hp = dict(learning_rate=3e-4, batch_size=256, gamma=0.98, tau=0.005,
              ent_coef=0.005, learning_starts=0, gradient_steps=1,
              buffer_size=args.steps + args.demo_episodes * 602 + n)
    training = cfg["training"]
    for key in ("bc_epochs", "bc_weight", "critic_warmup", "residual"):
        training.pop(key, None)
    training.update(hp, actor_lr=args.actor_lr, demo_episodes=args.demo_episodes,
                    policy="MlpPolicy", algorithm="SAC")
    first = 900000 + args.seed * 1000
    seeds = list(range(first, first + args.demo_episodes))
    jobs = [(seeds[i::n], training["demo_noise_std"], cfg, None, 1.0) for i in range(n)]
    with ProcessPoolExecutor(n) as pool:
        parts = list(pool.map(collect, jobs))
    demos = {key: np.concatenate([d[key] for d, _ in parts]) for key in parts[0][0]}
    save_resolved(cfg, out, dict(algorithm="SAC", init="bc_actor_only", source=str(init),
                  seed=args.seed, workers=n, steps=args.steps, interval=args.interval,
                  environment_version=ENV_VERSION, packages=package_versions(),
                  demo_first_seed=first, demo_success=sum(s for _,s in parts),
                  critic_warmup=args.critic_warmup, bc_weight=args.bc_weight))
    env = SubprocVecEnv([partial(FullEnv, cfg) for _ in range(n)], start_method="spawn")
    try:
        model = DirectSAC("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                          policy_kwargs=dict(net_arch=[256, 256]), **hp)
        model.actor_lr, model.interval = args.actor_lr, args.interval
        model.actor.load_state_dict(source.actor.state_dict())
        model.set_logger(configure(str(out / "log"), ["csv"]))
        count = fill_buffer(model, demos)
        model.bc_weight = args.bc_weight
        model.demos = (torch.as_tensor(demos["obs"]), torch.as_tensor(demos["label"]),
                       torch.as_tensor(sample_weights(demos["obs"], demos["label"]), dtype=torch.float32))
        if args.critic_warmup:
            model.warm_critic(args.critic_warmup, hp["batch_size"])
        sample = demos["obs"][:512]
        initial = source.predict(sample, deterministic=True)[0]
        np.testing.assert_allclose(initial, model.predict(sample, deterministic=True)[0], atol=1e-6)
        print(f"BC warm start verified, replay demonstrations: {count}", flush=True)
        model.learn(args.steps, callback=SaveAfterUpdate(), log_interval=10)
        final = out / "policy_final.zip"
        model.save(final, exclude=["demos"])
        restored = SAC.load(final, device="cpu")
        action = restored.predict(sample, deterministic=True)[0]
        delta = np.abs(action - initial).mean(0)
        assert not hasattr(restored.policy, "base") and restored._n_updates > 0
        assert np.isfinite(action).all() and (delta > 0).all()
        np.testing.assert_allclose(action, model.predict(sample, deterministic=True)[0], atol=1e-6)
        print("Single SAC actor verified:", restored._n_updates, "updates, mean deltas", delta)
    finally:
        env.close()


if __name__ == "__main__":
    run()


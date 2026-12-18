"""Train and evaluate a single SAC policy with no scripted task phases at inference.

Run from the repository root: python -m learning.single --help
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from learning.env import load_config, save_resolved
from learning.evaluate import DEFAULT_VIDEO_CAMERAS, record_video, run_trial
from learning.single_env import SinglePolicyEnv
from robot.single import ACTION_SIZE, OBS_SIZE, VERSION, validate_manifest, write_manifest

RESULTS = ("initial_x_m", "initial_y_m", "initial_yaw_rad", "near_start", "success",
           "termination_reason", "elapsed_s", "ticks", "ever_grasped", "lifted",
           "carried", "placed", "hold_elapsed_s", "ik_reject_count", "mean_action_change")


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda value: value.item()), encoding="utf-8")


def _save(model, path, config, **metadata):
    model.save(path)
    write_manifest(path, config, steps=int(model.num_timesteps),
                   gradient_updates=int(model._n_updates), **metadata)


def _load(path, config, device):
    validate_manifest(path, config)
    model = SAC.load(path, device=device)
    if (model.action_space.shape != (ACTION_SIZE,) or model.observation_space.shape != (OBS_SIZE,)
            or not np.all(model.action_space.low == -1) or not np.all(model.action_space.high == 1)):
        raise ValueError("expected single-policy SAC observation[27], action[5] in [-1,1]")
    return model


class TrainingLog(BaseCallback):
    """Track full and easy resets separately. Never select a model on test seeds."""

    def __init__(self, env, directory, args, csv_file, demos=None):
        super().__init__()
        self.env, self.directory, self.args = env, directory, args
        self.csv_file = csv_file
        self.csv = csv.DictWriter(csv_file, fieldnames=("steps", *RESULTS))
        self.csv.writeheader()
        self.episodes = self.successes = self.full = self.full_successes = 0
        self.demos = demos

    def _on_step(self):
        n = self.num_timesteps
        if self.args.curriculum_steps:
            self.env.set_difficulty(min(n / self.args.curriculum_steps, 1.0))
        if self.locals["dones"][0]:
            info = self.locals["infos"][0]
            self.csv.writerow(dict(steps=n, **{k: info[k] for k in RESULTS}))
            self.csv_file.flush()
            self.episodes += 1
            self.successes += int(info["success"])
            if not info["near_start"]:
                self.full += 1
                self.full_successes += int(info["success"])
        if n % 1000 == 0:
            print(f"step {n}/{self.args.steps}  full {self.full_successes}/{self.full}  "
                  f"all {self.successes}/{self.episodes}", flush=True)
        if self.args.save_every and n % self.args.save_every == 0 and n < self.args.steps:
            _save(self.model, self.directory / f"step_{n}.zip", self.env.config,
                  kind="checkpoint", demonstrations=self.args.demos)
        return True

    def _on_rollout_end(self):
        # Optional supervised updates only while learning, with no demo data
        # serialized in the resulting SAC actor. Prevent rapid forgetting.
        if self.demos is None or self.num_timesteps >= self.args.anchor_steps:
            return
        obs, actions = self.demos
        indices = torch.randint(len(obs), (self.args.batch_size,), device=obs.device)
        actor = self.model.actor
        prediction = actor(obs[indices], deterministic=True)
        weight = 1.0 - self.num_timesteps / self.args.anchor_steps
        loss = weight * (prediction - actions[indices]).square().mean()
        actor.optimizer.zero_grad()
        loss.backward()
        actor.optimizer.step()


def train(args, cfg):
    if args.teacher and not args.demos:
        raise ValueError("--teacher requires --demos > 0")
    if args.init and args.demos:
        raise ValueError("choose either --init or --demos")
    if args.anchor_steps and not args.demos:
        raise ValueError("--anchor-steps requires --demos > 0")
    if args.curriculum_steps >= args.steps:
        raise ValueError("--curriculum-steps must be smaller than --steps")
    warmup = args.warmup
    if warmup is None:
        warmup = 0 if args.demos or args.init else min(5000, args.steps // 5)
    if warmup >= args.steps:
        raise ValueError("--warmup must be smaller than --steps")
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    options = dict(vars(args), warmup=warmup, version=VERSION, observation_size=OBS_SIZE,
                   action_size=ACTION_SIZE, algorithm="SAC", torch=str(torch.__version__))
    save_resolved(cfg, out, options)
    env = SinglePolicyEnv(config=cfg, variant=args.variant, dropout_probability=args.dropout,
                          difficulty=0.0 if args.curriculum_steps else 1.0)
    try:
        params = cfg["training"]
        previous = _load(args.init, cfg, args.device) if args.init else None
        # The five lab candidates use different actor and critic widths.
        policy_kwargs = previous.policy_kwargs if previous else dict(net_arch=params["net_arch"])
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs,
                    learning_rate=args.lr, gamma=args.gamma, tau=float(params["tau"]),
                    learning_starts=warmup, buffer_size=int(params["buffer_size"]),
                    batch_size=args.batch_size, ent_coef=args.ent_coef, device=args.device,
                    train_freq=1, gradient_steps=1, seed=args.seed, verbose=0)
        if previous:
            model.policy.load_state_dict(previous.policy.state_dict())
            del previous
        demos = None
        if args.demos:
            from learning.single_demo import collect_demos, pretrain_actor
            print(f"Collecting {args.demos} successful simulation demonstrations", flush=True)
            obs, actions = collect_demos(cfg, args.demos, args.seed + 10000, teacher_path=args.teacher)
            stats = pretrain_actor(model, obs, actions, epochs=args.epochs, seed=args.seed)
            _json(out / "bc.json", stats)
            _save(model, out / "bc.zip", cfg, kind="imitation", demonstrations=args.demos)
            print(f"Imitation only: {stats}", flush=True)
            if args.anchor_steps:
                demos = tuple(torch.as_tensor(x, device=model.device, dtype=torch.float32)
                              for x in (obs, actions))
        print(f"SAC: {args.steps} steps, {warmup} warmup, {out}", flush=True)
        # Loading a legacy teacher or the --init model may change global RNGs.
        model.set_random_seed(args.seed)
        with (out / "training.csv").open("w", encoding="utf-8", newline="") as f:
            log = TrainingLog(env, out, args, f, demos)
            try:
                model.learn(total_timesteps=args.steps, callback=log)
            except KeyboardInterrupt:
                _save(model, out / "interrupted.zip", cfg, kind="interrupted", demonstrations=args.demos)
                raise
        _save(model, out / "policy.zip", cfg, kind="sac", demonstrations=args.demos)
        metrics = dict(steps=model.num_timesteps, gradient_updates=model._n_updates,
                       elapsed_s=round(time.monotonic() - start, 2), episodes=log.episodes,
                       successes=log.successes, full_episodes=log.full, full_successes=log.full_successes)
        _json(out / "training.json", metrics)
        print(metrics)
    finally:
        env.close()


def evaluate(args, cfg):
    model = _load(args.model, cfg, args.device)
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    env = SinglePolicyEnv(config=cfg, render_mode="rgb_array" if args.video else None)
    rows = []
    try:
        with (out / "trials.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=("seed", *RESULTS, "reward"))
            writer.writeheader()
            for seed in seeds:
                info, reward = run_trial(env, model, seed)
                row = dict(seed=seed, **{k: info[k] for k in RESULTS}, reward=reward)
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(f"seed {seed}: {info['termination_reason']} {info['elapsed_s']:.2f} s", flush=True)
        summary = dict(model=args.model, sha256=validate_manifest(args.model, cfg)["sha256"],
                       seeds=seeds, trials=len(seeds),
                       mean_action_change=float(np.mean([r["mean_action_change"] for r in rows])),
                       **{key: sum(int(r[key]) for r in rows)
                          for key in ("ever_grasped", "lifted", "carried", "placed", "success")})
        _json(out / "summary.json", summary)
        save_resolved(cfg, out, dict(version=VERSION, full_start=True, dropout=0.0, seeds=seeds))
        print(summary)
        if args.video:
            fps = round(1 / env.dt)
            if not math.isclose(env.dt * fps, 1.0):
                raise ValueError("control period does not match an integer video frame rate")
            video = record_video(model, env, seeds, out / "trials.mp4", fps, list(DEFAULT_VIDEO_CAMERAS))
            _json(out / "video.json", video)
            if video["successes"] != summary["success"]:
                raise RuntimeError("deterministic video replay result mismatch, check recording")
    finally:
        env.close()


def _count(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def _positive(text):
    value = _count(text)
    if not value:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config.yaml")
    common.add_argument("--out", required=True, help="new directory, never overwrites a run")
    common.add_argument("--device", default="cpu")
    common.add_argument("--threads", type=_positive, default=1)
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train", parents=[common])
    t.add_argument("--variant", choices=("baseline", "smooth"), default="smooth")
    t.add_argument("--steps", type=_positive, default=100000)
    t.add_argument("--seed", type=_count, default=12)
    t.add_argument("--demos", type=_count, default=0, help="successful teacher rollouts, 0 = no imitation")
    t.add_argument("--teacher", help="legacy 2D SAC zip for demonstrations, default is scripted XY")
    t.add_argument("--epochs", type=_positive, default=50, help="initial behavior cloning epochs")
    t.add_argument("--anchor-steps", type=_count, default=0, help="continue supervised updates for N SAC steps")
    t.add_argument("--init", help="single policy weights only, fresh optimizer and replay")
    t.add_argument("--save-every", type=_count, default=10000)
    t.add_argument("--curriculum-steps", type=_count, default=0, help="ramp full starts from 0 to 100 percent")
    t.add_argument("--dropout", type=float, default=0.0, help="training camera miss probability per tick")
    t.add_argument("--warmup", type=_count)
    t.add_argument("--lr", type=float, default=0.0003)
    t.add_argument("--batch-size", type=_positive, default=256)
    t.add_argument("--gamma", type=float, default=0.995)
    t.add_argument("--ent-coef", default="auto_0.01")
    e = sub.add_parser("eval", parents=[common])
    e.add_argument("--model", required=True)
    e.add_argument("--seeds", type=_count, nargs="+", default=list(range(10)))
    e.add_argument("--video", action="store_true", help="render the full trials, requires OpenGL")
    args = p.parse_args(argv)
    if args.mode == "train" and (not 0 < args.lr < math.inf or not 0 < args.gamma <= 1
                                  or not 0 <= args.dropout <= 1):
        p.error("expected lr > 0, gamma in (0,1], dropout in [0,1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    (train if args.mode == "train" else evaluate)(args, cfg)


if __name__ == "__main__":
    main()

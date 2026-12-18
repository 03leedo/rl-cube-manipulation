"""Reproduce the five single-SAC candidate experiment in independent output directories."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from learning.env import load_config
from learning.single_demo import _rollout, _teacher, pretrain_actor
from learning.single_env import SinglePolicyEnv
from learning.single import _save
from stable_baselines3 import SAC

DESCEND = 'policies/descend_ftpc_n_s12/policy.zip'
STANDARD = 'policies/policy_final.zip'
CANDIDATES = {
    'P1': dict(seed=1100, teacher=DESCEND, noise=0.0, friction=None, variant='smooth'),
    'P2': dict(seed=2100, teacher=STANDARD, noise=0.0, friction=None, variant='smooth'),
    'P3': dict(seed=3100, teacher=None, noise=0.0, friction=None, variant='baseline'),
    'P4': dict(seed=4100, teacher=DESCEND, noise=0.0005, friction=None, variant='smooth'),
    'P5': dict(seed=5100, teacher=DESCEND, noise=0.0, friction=[0.5, 1.1], variant='smooth'),
}


def config_for(params):
    cfg = load_config()
    noise = params['noise']
    if noise:
        cfg['training']['observation_noise'] = dict(cube_xy_std_m=noise,
            cube_xy_bias_std_m=noise, cube_yaw_std_rad=0.035)
    if params['friction']:
        cfg['training']['friction_scale_range'] = params['friction']
    return cfg


def collect(name, directory, count):
    """Cache per-episode data. An interrupted run resumes at the first missing episode."""
    params = CANDIDATES[name]
    directory.mkdir(exist_ok=True, parents=True)
    cfg = config_for(params)
    controller, predictor = _teacher(cfg, params['teacher'])
    env = SinglePolicyEnv(config=cfg, variant=params['variant'])
    start = time.monotonic()
    done = 0
    try:
        for offset in range(4 * count):
            seed = params['seed'] + 10000 + offset
            file = directory / f"{seed}.npz"
            if not file.exists():
                samples, reason = _rollout(env, controller, predictor, seed)
                if not samples:
                    continue
                obs, act = zip(*samples)
                np.savez(file, obs=np.stack(obs), act=np.stack(act))
            done += 1
            if done % 10 == 0:
                print(name, 'episodes', done, 'elapsed', round(time.monotonic()-start, 1), flush=True)
            if done == count:
                return
        raise RuntimeError(f"insufficient demonstrations: {done}/{count}")
    finally:
        env.close()


def initial(name, root, count):
    params = CANDIDATES[name]
    directory = root / name
    collect(name, directory / 'demo', count)
    files = sorted((directory / 'demo').glob('*.npz'))[:count]
    pairs = []
    for file in files:
        with np.load(file) as data:
            pairs.append((data['obs'], data['act']))
    obs, act = (np.concatenate(items) for items in zip(*pairs))
    cfg = config_for(params)
    env = SinglePolicyEnv(config=cfg, variant=params['variant'])
    try:
        model = SAC('MlpPolicy', env, policy_kwargs=dict(net_arch=[256, 256]), device='cpu',
                    seed=params['seed'], learning_rate=0.0001, buffer_size=60000, learning_starts=0,
                    ent_coef='auto_0.01', gamma=0.995)
        stats = pretrain_actor(model, obs, act, epochs=100, seed=params['seed'])
        print(name, stats, flush=True)
        _save(model, directory / 'bc.zip', cfg, kind='imitation', demonstrations=count)
        (directory / 'demo.json').write_text(json.dumps(dict(**params, **stats,
            demo_seeds=[int(f.stem) for f in files]), indent=2))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=list(CANDIDATES))
    parser.add_argument("--root", type=Path, default=Path("runs/five"))
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(1)
    initial(args.candidate, args.root, args.count)


if __name__ == "__main__":
    main()

"""Reproducible MuJoCo rollouts of the final 34x5 actor. Offline only."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import os

import numpy as np
import torch

from learning.env import load_config
from learning.evaluate import load_sac

ROOT = Path('policies')
PARENT = ROOT / 'free_sac_56_mix/policy_final.zip'
BASE_HASH = '5ffd287591420eacf114ff5d19a4fa1e0dc1340616a77f46721fd360baac3b44'
CALIBRATIONS = ('mix', 'aim10', 'left5', 'left7', 'fine9')
STARTS = {'train': 712000, 'dev': 723000, 'test': 734000}
_MODELS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_calibration(path):
    """Only evaluate and distribute the settings recorded in final's manifest."""
    expected = dict(line.split("  ", 1)[::-1] for line in
                    Path("docs/final.sha256").read_text(encoding="utf-8").splitlines())
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if expected.get(path.as_posix()) != digest:
        raise ValueError(f"Unexpected calibration: {path}")


@lru_cache(maxsize=5)
def config(name):
    src = PARENT if name == 'mix' else ROOT / 'final' / name / PARENT.name
    if sha(src) != BASE_HASH:
        raise ValueError(f'Unexpected source weights: {src}')
    settings = src.with_name('config_resolved.yaml')
    check_calibration(settings)
    cfg = load_config(settings)
    if (cfg['observation']['version'] != 'g15_free_v2' or cfg['control']['action_size'] != 5
            or cfg['control']['policy_period_s'] != .05):
        raise ValueError('Expected the 20 Hz final free policy')
    return cfg


def cases(split, count):
    """Each profile sees the same placement seeds. Test is reserved until selection."""
    for i in range(count):
        seed = STARTS[split] + i
        for profile in ('delay', 'normal'):
            yield dict(seed=seed, profile=profile, calibration=CALIBRATIONS[i % 5],
                       delay=(2 + i % 3 if profile == 'delay' else 0),
                       kp=((12, 13, 15, 17)[i % 4] if profile == 'delay' else 0))


def scene(case):
    # Reuse the final snapshot's contact, servo and camera implementation.
    # sim_mj loads one trusted local actor on import; it never selects our candidates.
    os.environ['SIM_MODEL'] = str(PARENT)
    from experiments.sac56.sim_mj import Sim
    cfg = deepcopy(config(case['calibration']))
    cfg['training'].update(edge_probability=0., miss_probability=0.)
    if case['delay']:
        cfg['model']['start_center_range'].update(
            x_m=[.238, .248], y_m=[-.002, .008], z_m=[.063, .076], roll_rad=[1.25, 1.52])
        cfg['model']['real_servo']['kp_range'] = [case['kp']] * 2
    env = Sim(config=cfg)
    env.hidden = False
    env.blackout = 21.76 if case['delay'] else 0.
    obs, _ = env.reset(seed=case['seed'])
    env.delay = [env.data.ctrl[env.robot.actuators].copy() for _ in range(case['delay'])]
    return env, obs


def excess(signal):
    """Path length beyond a monotone movement, in the input units."""
    v = np.asarray(signal, float)
    return float(max(0., np.abs(np.diff(v)).sum() - abs(v[-1] - v[0])))


def transport(xyz, closed, held, goal):
    """First continuously commanded grasp, central 60% of projected XY progress.

    Use for training labels and scoring only. Never send this window to the actor.
    """
    candidates = np.flatnonzero(closed & held)
    if not len(candidates):
        return None
    start = int(candidates[0])
    seq = np.flatnonzero(~closed[start:])
    end = start + int(seq[0]) if len(seq) else len(xyz)
    v = np.array(goal) - xyz[start, :2]
    if v @ v < .03 ** 2:
        return None
    fraction = (xyz[start:end, :2] - xyz[start, :2]) @ v / (v @ v)
    lo = np.flatnonzero(fraction >= .2)
    hi = np.flatnonzero(fraction >= .8)
    if not len(lo) or not len(hi) or hi[0] - lo[0] < 4:
        return None
    return slice(start + int(lo[0]), start + int(hi[0]) + 1)


def run(job):
    case, folder, traces = job
    env, obs = scene(case)
    try:
        events = []
        policy = _MODELS[folder]
        goal = env.config['task']['goal_center_xy_m']
        for tick in range(600):
            m = env._measured
            act = policy.predict(obs, deterministic=True)[0]
            pos = m['eef'].copy()
            wrist = env.robot.qpos()[4]
            held = bool(m['grasped'])
            old_obs = obs
            obs, reward, end, timeout, info = env.step(act)
            target = env.controller.target
            events.append((old_obs, act, pos, target, wrist, not env.controller.open_command, held,
                           reward, obs, end))
            if end or timeout:
                break
        states, acts, xyz, targets, roll, closed, held, rew, nxt, terminal = (
            np.asarray(column) for column in zip(*events))
        window = transport(xyz, closed, held, goal)
        r = dict(**case, success=bool(info['success']), reason=env._termination_reason or 'limit',
                 ticks=len(events), grasp=bool(held.any()), closes=int(np.sum(np.diff(closed.astype(int), prepend=0) > 0)),
                 window=None)
        if window:
            r.update(window=[window.start, window.stop], z_mm=excess(xyz[window, 2])*1000,
                     command_z_mm=excess(targets[window, 2])*1000,
                     roll_deg=excess(roll[window])*180/np.pi,
                     height_min_mm=float(np.min(xyz[window, 2])*1000),
                     duration_s=.05*(window.stop-window.start-1))
        if traces:
            np.savez(folder / f"{case['profile']}_{case['seed']}.npz",
                     obs=states, actions=acts, xyz=xyz, targets=targets, closed=closed, held=held,
                     rewards=rew, next_obs=nxt, terminal=terminal, roll=roll)
        return folder, r
    finally:
        env.close()


def collect(models, dest, split, count, workers, traces):
    if count < 1 or count > 1000 or workers < 1 or len(models) != len(set(models)):
        raise ValueError('Expected distinct models and positive counts (max 1000 seeds per split)')
    torch.set_num_threads(1)
    config('mix')
    os.environ['SIM_MODEL'] = str(PARENT)
    from experiments.sac56 import sim_mj  # initialize the legacy benchmark before forking
    dest.mkdir(parents=True, exist_ok=False)
    folders = []
    for path in models:
        folder = dest / path.parent.name
        folder.mkdir()
        folders.append(folder)
        _MODELS[folder] = sim_mj.policy if path == PARENT else load_sac(path)
        (folder / 'model.json').write_text(json.dumps(dict(
            model=str(path), sha256=sha(path), split=split, seeds=count), indent=2))
    jobs = [(case, folder, traces) for case in cases(split, count) for folder in folders]
    # WSL/Linux CPU workers. Load weights once before forking.
    with get_context('fork').Pool(workers) as pool:
        for i, (folder, row) in enumerate(pool.imap(run, jobs), 1):
            with (folder / 'results.jsonl').open('a') as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            if i % 20 == 0 or i == len(jobs):
                print('rollouts', i, '/', len(jobs), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, nargs='+', default=[PARENT])
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--split', choices=STARTS, required=True)
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--traces', action='store_true')
    args = parser.parse_args()
    collect(args.models, args.dest, args.split, args.count, args.workers, args.traces)

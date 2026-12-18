"""Collect noisy teacher corrections, fit a 5-output actor and fine-tune with SAC.

The teacher, its states and perturbed commands only exist in simulation during
training. Exported files are plain SB3 SAC models with the shared 27x5 contract.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from learning.five import CANDIDATES, config_for
from learning.single_demo import _teacher
from learning.single_env import SinglePolicyEnv
from robot.single import encode_action


def teacher_action(env, controller, predict, dt):
    state = env._controller_state(env._measured)
    xy = predict(controller, state) if controller.policy_active else (0.0, 0.0)
    command, _ = controller.update(state, xy, dt)
    if command.done:
        return None
    roll = env.robot.roll_to_align(command.grasp_yaw_rad, command.grasp_yaw_period_rad)
    return encode_action(state.eef_position_m, env.robot.qpos()[4], command.target_position_m,
                         roll, 1.0 if command.gripper_open else -1.0, env.single_spec)


# First five joints of the 12/16 08:24:02 from_current_goal. Use the
# simulator's open grip. This is a training reset only, never a motor target.
ALIGNED = np.array([.15033,-.96487,1.45575,.06903,1.51251])


def mask_camera(demo, rng):
    # Intermittent occlusion. The teacher sees the cube, the student sees the
    # last valid measurement, the missing flag and elapsed time.
    labels = np.array([a[4] for _, a in demo])
    closed = np.flatnonzero(labels < 0)
    if not len(closed):
        return
    start = max(1, int(closed[0]) - int(rng.integers(0,6)))
    end = min(len(demo), int(closed[-1]) + int(rng.integers(1,10)))
    old = demo[start-1][0]
    cube_xy = old[10:12]*[.5,.25]+old[14:16]*.25
    for i in range(start, end):
        obs = demo[i][0]
        obs[14:16] = np.clip((cube_xy-obs[10:12]*[.5,.25])/.25, -1, 1)
        obs[16:18] = old[16:18]
        obs[20:22] = [0, min(1.,(i-start+1)*.05/2)]


def perturbation_data(name, folder, count, noise, label, transfer=False):
    params = CANDIDATES[name]
    cfg = config_for(params)
    teacher, predict = _teacher(cfg, params['teacher'])
    env = SinglePolicyEnv(config=cfg, variant=params['variant'])
    start = time.monotonic()
    base = params['seed'] + (41000 if transfer else 21000)
    rng = np.random.default_rng(base)
    rows, seeds = [], []
    scales = np.asarray([1., 1., .85, .5, .12])
    try:
        for attempt in range(count * 5):
            seed = base + attempt
            if transfer:
                env.initial_qpos[:5] = ALIGNED + rng.normal(0, [.015,.008,.008,.008,.03])
            obs, _ = env.reset(seed=seed)
            teacher.reset()
            demo = []
            level = rng.uniform(.1, 1.) * noise
            for i in range(165):
                goal = teacher_action(env, teacher, predict, env.dt if i else 0.)
                if goal is None:
                    break
                demo.append((obs, goal))
                applied = np.clip(goal + scales * rng.normal(size=5) * level, -1, 1)
                obs, _, end, limit, info = env.step(applied)
                if end or limit:
                    if info['success']:
                        if transfer and rng.random() < .65:
                            mask_camera(demo, rng)
                        rows.extend(demo)
                        seeds.append(seed)
                    break
            if len(seeds) == count:
                break
            if attempt % 50 == 49:
                print(name, 'perturb', len(seeds), 'of', attempt+1, 'elapsed', round(time.monotonic()-start), flush=True)
    finally:
        env.close()
    if len(seeds) < count:
        raise RuntimeError(f"insufficient teacher examples: {len(seeds)}/{count}")
    np.savez(folder / (label+'.npz'), obs=np.stack([r[0] for r in rows]),
             act=np.stack([r[1] for r in rows]), seeds=seeds, sigma=noise)
    print(name, 'new demos', len(seeds), 'samples', len(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=CANDIDATES)
    p.add_argument('--root', type=Path, default=Path('runs/five'))
    p.add_argument('--count', type=int, default=220)
    p.add_argument('--noise', type=float, default=.15)
    p.add_argument('--label', default='perturbed')
    p.add_argument('--transfer',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    perturbation_data(args.name, args.root/args.name, args.count, args.noise, args.label,args.transfer)

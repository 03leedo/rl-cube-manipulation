"""Collect training-only low-pitch examples. No teacher is loaded during deployment."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import math

import numpy as np
import torch

from learning.five import CANDIDATES, config_for
from learning.five_refine import ALIGNED, mask_camera
from learning.single_demo import _teacher
from learning.single_env import SinglePolicyEnv
from robot.single import encode_action


def lab_config(name):
    cfg = config_for(CANDIDATES[name])
    cfg['model']['ik']['fixed_joint_pitch_rad'] = cfg['real']['tool_pitch_rad']
    cfg['model']['initial_qpos'][:5] = ALIGNED.tolist()
    return cfg


def teacher_step(env, controller, predict, dt, orientation):
    state = env._controller_state(env._measured)
    if orientation is not None:
        # Restrict jaw tilt in the *simulation teacher*. The actor still sees
        # the actual measured cube orientation, including all four quadrants.
        yaw = math.remainder(state.cube_yaw_rad, math.pi/2)
        state = replace(state, cube_yaw_rad=orientation * yaw)
    xy = predict(controller, state) if controller.policy_active else (0.0, 0.0)
    cmd, _ = controller.update(state, xy, dt)
    if cmd.done:
        return None
    roll = env.robot.roll_to_align(cmd.grasp_yaw_rad, cmd.grasp_yaw_period_rad)
    return encode_action(state.eef_position_m, env.robot.qpos()[4], cmd.target_position_m,
                         roll, 1. if cmd.gripper_open else -1., env.single_spec)


def sample(env, teacher, predict, seed, rng, orientation, noise):
    obs, info = env.reset(seed=seed)
    teacher.reset()
    demo = []
    scales = noise * np.array([1., 1., .75, .40, .15])
    for i in range(140):
        target = teacher_step(env, teacher, predict, env.dt if i else 0., orientation)
        if target is None:
            break
        demo.append((obs, target))
        applied = np.clip(target + scales * rng.normal(size=5), -1, 1)
        obs, _, end, limit, info = env.step(applied)
        if end or limit:
            break
    stage = next(k for k in ('success','placed','carried','lifted','ever_grasped')
                 if info[k]) if info['ever_grasped'] else 'miss'
    return demo, stage, np.asarray(info['cube_position_m'])[:2] * 1000


# Distinct teacher settings for data collection only. Height and release offset in mm.
# name: yaw fraction, grasp z, release z, release x offset, release y offset,
#       occlusion chance, maximum action noise.
PROFILES = {
    'P1': (.10, 14., 21., 0., 4., .50, .09),
    'P2': (.15, 14., 21., -.5, 4., .75, .10),
    'P3': (.00, 14., 21., 1., 4., .45, .13),
    'P4': (.10, 14., 21., 0., 3.5, .60, .10),
    'P5': (.20, 14., 21., -1., 3., .55, .09),
}


def collect(name, count, root, corners=False):
    cfg = lab_config(name)
    params = CANDIDATES[name]
    yaw, height, release, dx, dy, mask_prob, noise = PROFILES[name]
    if corners:
        yaw = dict(P1=.30, P2=.35, P3=.25, P4=.32, P5=.35)[name]
        height, dx, dy, noise = 15., -2., 3., .06
    profile = (yaw, height, release, dx, dy, mask_prob, noise)
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/('corners.npz' if corners else 'lab.npz')
    if path.exists():
        raise FileExistsError(path)
    teacher, predict = _teacher(cfg, params['teacher'])
    teacher.config = replace(teacher.config, grasp_height_m=height/1000., place_height_m=release/1000.,
                             place_offset_xy_m=(dx/1000.,dy/1000.))
    base = params['seed'] + (130000 if corners else 90000)
    rng = np.random.default_rng(base)
    stats = Counter()
    env = SinglePolicyEnv(config=cfg, variant=params['variant'])
    seeds, pairs, lengths = [], [], []
    try:
        for i in range((16 if corners else 4)*count):
            if corners:
                # Use separate seeds, never the fixed development or test placements.
                angle = np.random.default_rng(base+i).uniform(size=3)[2]*2*math.pi-math.pi
                if abs(math.remainder(angle,math.pi/2)) < math.radians(25):
                    continue
            env.initial_qpos[:5] = ALIGNED + rng.normal(0, [.018,.012,.012,.016,.032])
            demo, stage, _ = sample(env,teacher,predict,base+i,rng,yaw,noise*rng.uniform(.08,1.))
            stats[stage] += 1
            if stage == 'success':
                if rng.random() < mask_prob:
                    mask_camera(demo,rng)
                seeds.append(base+i)
                pairs.extend(demo)
                lengths.append(len(demo))
            if (i+1)%50==0:
                print(name,'successes',len(seeds),'of',i+1,flush=True)
            if len(seeds) == count:
                break
    finally:
        env.close()
    if len(seeds) != count:
        raise RuntimeError(f"{name} insufficient successes {stats}")
    x,y = zip(*pairs)
    np.savez(path,obs=np.stack(x),act=np.stack(y),seeds=seeds,lengths=lengths)
    metadata = dict(name=name, total=sum(stats.values()), outcomes=dict(stats), profile=profile,
                    pitch=cfg['real']['tool_pitch_rad'], samples=len(pairs),seeds=seeds)
    (folder/('corners.json' if corners else 'collection.json')).write_text(json.dumps(metadata,indent=2))
    print(name,'collected',len(seeds),len(pairs),stats,flush=True)


def probe(name, trials, extended):
    cfg = lab_config(name)
    teacher, predict = _teacher(cfg, CANDIDATES[name]['teacher'])
    env = SinglePolicyEnv(config=cfg)
    try:
        cases = [(1.,.019), (0.,.019), (0.,.016), (.25,.017), (0.,.021), (.50,.019)]
        if extended:
            cases = [(0.,.014), (.20,.014), (.20,.015), (.35,.015), (.15,.016)]
        for yaw, height in cases:
            if extended:
                teacher.config = replace(teacher.config, grasp_height_m=height, place_height_m=.021,
                                         place_offset_xy_m=(.001, .004))
            else:
                teacher.config = replace(teacher.config, grasp_height_m=height, place_height_m=height+.001)
            stats = Counter()
            pos = []
            for seed in range(81000,81000+trials):
                _, stage, xy = sample(env,teacher,predict,seed,np.random.default_rng(seed),yaw,.03)
                stats[stage] += 1
                if stage in ('carried','placed','success'):
                    pos.append(xy)
            print(name,yaw,height,dict(stats),np.mean(pos,0).round(1) if pos else [],flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=CANDIDATES)
    p.add_argument('--probe', type=int)
    p.add_argument('--count', type=int, default=240)
    p.add_argument('--root', type=Path, default=Path('runs/five_v2'))
    p.add_argument('--extended', action='store_true')
    p.add_argument('--corners', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.probe:
        probe(args.name, args.probe, args.extended)
    else:
        collect(args.name, args.count, args.root, args.corners)

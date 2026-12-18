"""Evaluate a phase-free policy on all requested seeds, including any failures."""
import argparse
from copy import deepcopy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from learning.single import _load, RESULTS
from learning.env import load_config
from learning.single_env import SinglePolicyEnv
from robot.single import validate_manifest, SingleObserver


class BlockedView(SingleObserver):
    """One artificial 1.2 s camera gap starting 1.2 s after reset."""
    def reset(self):
        super().reset()
        self.tick = 0

    def observe(self, q, eef_xyz, cube_xy, cube_yaw, visible, age_s, previous_action):
        if 24 <= self.tick < 48:
            visible = False
            age_s = (self.tick-23) * self.spec.period_s
        self.tick += 1
        return super().observe(q, eef_xyz, cube_xy, cube_yaw, visible, age_s, previous_action)


def evaluate(policy, seeds, dest, *, trace=False, cfg=None, scenario="normal", placements=None):
    if cfg is None:
        cfg = load_config()
    dest.mkdir(exist_ok=True, parents=True)
    agent = _load(policy, cfg, 'cpu')
    # Load against the original training contract. Only the evaluation
    # simulator may be varied in the paired lab pitch sensitivity test.
    sim_cfg = deepcopy(cfg)
    lab = scenario in ('lab_reference', 'lab_pitch')
    if lab:
        from scripts.lab_five import DEFAULTS, placement
        points = DEFAULTS if placements is None else dict(placement(p) for p in placements)
        if len(seeds) != len(points):
            raise ValueError("lab scenarios require exactly one seed per placement")
        if scenario == 'lab_pitch':
            sim_cfg['model']['ik']['fixed_joint_pitch_rad'] = float(cfg['real']['tool_pitch_rad'])
    elif placements:
        raise ValueError("custom placements require a lab scenario")
    env = SinglePolicyEnv(config=sim_cfg)
    if lab or scenario in ('aligned','obstruction'):
        from learning.five_refine import ALIGNED
        env.initial_qpos[:5] = ALIGNED
    if scenario == 'obstruction':
        env.observer = BlockedView(env.single_spec)
    start = time.monotonic()
    rows = []
    try:
        for index, seed in enumerate(seeds):
            options = None
            if lab:
                point = list(points)[index]
                x, y, degrees = points[point]
                options = dict(placement=dict(x_m=x/1000., y_m=y/1000., yaw_rad=math.radians(degrees)))
            obs, info = env.reset(seed=seed, options=options)
            total, distance, nearest = 0., 1., None
            samples = []
            while True:
                action = agent.predict(obs, deterministic=True)[0]
                obs, r, end, limit, info = env.step(action)
                total += r
                x,y,z = info['eef_position_m']
                cx,cy,cz = info['cube_position_m']
                if trace and (info['ticks'] <= 120 or info['ticks']%25 == 0):
                    samples.append([info['ticks'], x,y,z,cx,cy,cz,info['gripper_angle_rad'], *action.tolist(),
                        bool(info['grasped']),bool(info['lifted']),bool(info['carried'])])
                d = math.dist([x,y,z],[cx,cy,.019])
                if d < distance:
                    distance,nearest=d,info['ticks']
                if end or limit:
                    break
            if trace:
                np.savetxt(dest/f"trace_{seed}.csv", np.asarray(samples), delimiter=",", fmt="%.5f",
                           header="step,x,y,z,cx,cy,cz,grip,dx,dy,dz,droll,g,grasp,lift,carry",comments="")
            row = dict(seed=seed,**{k:info[k] for k in RESULTS},reward=round(total,5),
                       min_pick_mm=round(1000*distance,3),nearest_step=nearest)
            if lab:
                row['placement'] = point
            rows.append(row)
            with (dest/'trials.csv').open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)
    finally:
        env.close()
    out=dict(policy=str(policy),scenario=scenario,sha256=validate_manifest(policy,cfg)['sha256'], seeds=seeds, trials=len(rows),
             **{k:sum(int(r[k]) for r in rows) for k in ('ever_grasped','lifted','carried','placed','success')},
             mean_return=float(np.mean([r['reward'] for r in rows])),
             action_change=float(np.mean([r['mean_action_change'] for r in rows])),
             mean_ik_rejects=float(np.mean([r['ik_reject_count'] for r in rows])),
             mean_sim_time=float(np.mean([r['elapsed_s'] for r in rows])),
             duration_s=round(time.monotonic()-start,2))
    if lab:
        out['simulation_pitch_rad'] = sim_cfg['model']['ik']['fixed_joint_pitch_rad']
    (dest/'summary.json').write_text(json.dumps(out,indent=2))
    print(policy, [out[k] for k in ['ever_grasped','lifted','carried','placed','success']], round(out['mean_return'],2), out['duration_s'], flush=True)
    return out


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--root',type=Path,default=Path('runs/five'))
    parser.add_argument('--checkpoint',default='bc')
    parser.add_argument('--label',default='dev')
    parser.add_argument('--start',type=int,default=100)
    parser.add_argument('--count',type=int,default=5)
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--placements', nargs='+', help='A B C D or name:X_mm:Y_mm:yaw_deg. Put candidate first.')
    parser.add_argument('--scenario',choices=('normal','aligned','obstruction','lab_reference','lab_pitch'),default='normal')
    args=parser.parse_args()
    torch.set_num_threads(1)
    folder=args.root/args.name
    evaluate(folder/(args.checkpoint+'.zip'),list(range(args.start,args.start+args.count)),folder/args.label,
             trace=args.trace,scenario=args.scenario,placements=args.placements)

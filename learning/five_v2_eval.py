"""Select low-pitch SAC checkpoints on dev data and evaluate fixed policies on paired trials."""
import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import torch

from learning.env import load_config
from learning.five import CANDIDATES
from learning.five_eval import BlockedView
from learning.five_refine import ALIGNED
from learning.single import _load, RESULTS
from learning.single_env import SinglePolicyEnv
from robot.adapter import Arm, forward_matrix
from robot.single import validate_manifest
from robot.single_runtime import SinglePolicy
from scripts.five_first_step import first_command, POSES
from scripts.five_v2_ik import PLACEMENTS


LAB = {k:PLACEMENTS[k] for k in 'ABCD'}
LAB.update(E=(290,40,0), F=(300,50,0), G=(280,50,-5), H=(310,-20,0),
           I=(300,-10,0), J=(275,30,5), K=(285,40,5))
NEAR_D = {k:v for k,v in PLACEMENTS.items() if k.startswith('D') and k!='D'}
DEV = {'pitch':range(500,510), 'pitch_block':range(550,555),
       'normal':range(600,605), 'aligned':range(605,609), 'start_d':{'D':LAB['D']}}
TEST = {'pitch':range(1000,1020), 'pitch_block':range(1000,1020), 'near_d':NEAR_D}
RECHECK = {'normal':range(10), 'aligned':range(200,210), 'obstruction':range(200,210), 'lab':LAB}
LOW = {'pitch','pitch_block','lab','near_d','start_d'}
COUNT = ('success','placed','carried','lifted','ever_grasped')


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def measure(path, cases, dest, *, development=False):
    cfg = load_config()
    sha = validate_manifest(path,cfg)['sha256']
    agent = _load(path,cfg,'cpu')
    dest.mkdir(parents=True, exist_ok=True)
    summary = dict(sha256=sha, development=development, scores={}, attempts={})
    out = []
    for scenario, points in cases.items():
        sim = deepcopy(cfg)
        if scenario in LOW:
            sim['model']['ik']['fixed_joint_pitch_rad'] = sim['real']['tool_pitch_rad']
        env = SinglePolicyEnv(config=sim)
        if scenario != 'normal':
            env.initial_qpos[:5] = ALIGNED
        if scenario in ('pitch_block','obstruction'):
            env.observer = BlockedView(env.single_spec)
        try:
            rows = []
            for index, key in enumerate(points):
                options = None
                seed = key
                if isinstance(points,dict):
                    x,y,yaw = points[key]
                    options = dict(placement=dict(x_m=x/1000., y_m=y/1000., yaw_rad=math.radians(yaw)))
                    if scenario == 'near_d':
                        seed = 1050 + index
                    elif scenario == 'start_d':
                        seed = 420
                    else:
                        seed = 400+index if index < 3 else 420+index-3
                obs, _ = env.reset(seed=seed,options=options)
                total = 0.
                while True:
                    action = agent.predict(obs,deterministic=True)[0]
                    obs, reward, end, limit, info = env.step(action)
                    total += reward
                    if end or limit:
                        break
                    if development and info['ticks'] >= 160:
                        info['termination_reason'] = 'development_cutoff'
                        break
                row = dict(scenario=scenario, case=key, seed=seed,
                           pitch_rad=sim['model']['ik']['fixed_joint_pitch_rad'],
                           **{k:info[k] for k in RESULTS},reward=round(total,5),sha256=sha)
                rows.append(row)
                out.append(row)
            summary['scores'][scenario] = sum(int(r['success']) for r in rows)
            summary['attempts'][scenario] = len(rows)
        finally:
            env.close()
    summary.update({k:sum(int(r[k]) for r in out) for k in COUNT})
    summary.update(ik_rejects=sum(r['ik_reject_count'] for r in out),
                   change=sum(r['mean_action_change'] for r in out)/len(out))
    with (dest/'trials.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    if development:
        policy = SinglePolicy(Arm(cfg),path)
        peaks = []
        for pose in POSES.values():
            q = policy.arm.feedback(pose)
            fk = forward_matrix(q[:5])[:3,3]
            try:
                attempt = first_command(policy,q,fk,LAB['D'])
            except ValueError as exc:
                summary.setdefault('first_command_errors',[]).append(str(exc))
                peaks.append(99.)
            else:
                peaks.append(attempt['max_joint_delta_rad'] if attempt['ok'] else 99.)
        summary['D_peak_rad'] = max(peaks)
    dump(dest/'summary.json',summary)
    print(path,summary['scores'],summary.get('D_peak_rad',''),flush=True)
    return summary


def rank(result):
    s = result['scores']
    return (result['D_peak_rad'] < 99., s['start_d'],
            result['success'], s['pitch']+s['pitch_block'], result['placed'],
            result['carried'], result['lifted'], -result['ik_rejects'], -result['change'])


def select(folder, names, publish):
    if (folder/'policy.zip').exists():
        raise FileExistsError('Release already exists, select in a separate directory')
    cfg = load_config()
    results = {}
    for name in names:
        path = folder/(name+'.zip')
        dest = folder/'dev'/name
        # Always rerun in fresh experiments, so changed cases and calibrations
        # cannot silently inherit scores computed under earlier settings.
        results[name] = measure(path,DEV,dest,development=True)
    winner = max(results,key=lambda n:rank(results[n]))
    print(folder.name,'winner',winner,results[winner]['scores'],flush=True)
    if publish:
        if results[winner]['D_peak_rad'] >= 99:
            raise ValueError('D first command failed. No release.')
        meta = validate_manifest(folder/(winner+'.zip'),cfg)['training']
        if not meta['gradient_updates'] or meta['candidate'] != folder.name:
            raise ValueError('Wrong SAC checkpoint')
        for ext in ('.zip','.single.json'):
            shutil.copyfile(folder/(winner+ext),folder/('policy'+ext))
        validate_manifest(folder/'policy.zip',cfg)
        dump(folder/'selection.json',dict(winner=winner,results=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=CANDIDATES)
    p.add_argument('--root',type=Path,default=Path('runs/five_v2'))
    p.add_argument('--source',type=Path,default=Path('runs/five'))
    p.add_argument('--mode',choices=('select','before','after','recheck'),default='select')
    p.add_argument('--names',default='adapt_200,adapt_600,adapt_1200,adapt')
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = args.root/args.name
    if args.mode=='select':
        select(folder,args.names.split(','),args.publish)
    else:
        policy = (args.source/args.name if args.mode=='before' else folder)/'policy.zip'
        if (folder/args.mode/'trials.csv').exists():
            raise FileExistsError('Evaluation already exists, use a new run folder')
        measure(policy,RECHECK if args.mode=='recheck' else TEST,folder/args.mode)


if __name__=='__main__':
    main()

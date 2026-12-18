"""Select candidates on development placements, then evaluate on unused seeds."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from learning.env import load_config
from learning.five import CANDIDATES
from learning.five_eval import evaluate
from robot.single import validate_manifest


def score(summary):
    return tuple(summary[k] for k in ('success', 'placed', 'carried', 'lifted', 'ever_grasped')) + (
        -summary['mean_ik_rejects'], -summary['action_change'])


def compare(folder, names, seeds, directory, *, use_cache=True, cfg=None, scenario='normal'):
    rows=[]
    if cfg is None:
        cfg=load_config()
    for name in names:
        model=folder/(name+'.zip')
        meta=validate_manifest(model,cfg)
        dest=folder/directory/name
        path=dest/'summary.json'
        if use_cache and path.is_file():
            summary=json.loads(path.read_text())
            if (summary.get('sha256') == meta['sha256'] and summary.get('seeds') == seeds
                    and summary.get('scenario') == scenario):
                rows.append((name,summary))
                continue
        result=evaluate(model,seeds,dest,cfg=cfg,scenario=scenario)
        rows.append((name,result))
    return rows


def choose(folder, names, seeds, label, publish, transfer_check=False):
    results=compare(folder,names,seeds,label)
    winner, summary=max(results,key=lambda item: score(item[1]))
    checks = {}
    if transfer_check:
        # Compare the best model from each demonstration dataset on the
        # same two additional development conditions before final testing.
        finalists = []
        for prefix in ('rl', 'pose_rl'):
            pool = [(n, s) for n, s in results if n == prefix or n.startswith(prefix + '_')]
            if not pool:
                raise ValueError('Supply both rl and pose_rl checkpoints for --transfer-check')
            finalists.append(max(pool, key=lambda item: score(item[1]))[0])
        for scenario in ('aligned', 'obstruction'):
            checks[scenario] = dict(compare(folder, finalists, list(range(150, 156)),
                                           label + '_' + scenario, scenario=scenario))
        def combined(name):
            normal = dict(results)[name]
            scores = [score(normal)] + [score(group[name]) for group in checks.values()]
            return tuple(map(sum, zip(*scores))) + score(normal)
        winner = max(finalists, key=combined)
        summary = dict(results)[winner]
        print(folder.name, 'development successes out of 20',
              {n: combined(n)[0] for n in finalists}, flush=True)
    print(folder.name,'selected',winner,summary['success'],'/',len(seeds),flush=True)
    if publish:
        manifest=validate_manifest(folder/(winner+'.zip'),load_config())
        if not manifest['training'].get('gradient_updates'):
            raise ValueError("Refuse to label a demonstration-only model as SAC")
        (folder/'selection.json').write_text(json.dumps(
            dict(winner=winner,validation=label,seeds=seeds,scores=dict(results),checks=checks),indent=2))
        for ext in ('.zip','.single.json'):
            shutil.copyfile(folder/(winner+ext),folder/('policy'+ext))
        validate_manifest(folder/'policy.zip',load_config())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate',choices=CANDIDATES)
    p.add_argument('--root',type=Path,default=Path('runs/five'))
    p.add_argument('--names',default='rl_200,rl_1000,rl_2500,rl,pose_rl_200,pose_rl_1000,pose_rl')
    p.add_argument('--transfer-check',action='store_true')
    p.add_argument('--label',default='selection_dev')
    p.add_argument('--start',type=int,default=100)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--publish',action='store_true',help='copy the selected SAC checkpoint to policy.zip')
    args=p.parse_args()
    torch.set_num_threads(1)
    choose(args.root/args.candidate,args.names.split(','),list(range(args.start,args.start+args.count)),
           args.label, args.publish, args.transfer_check)

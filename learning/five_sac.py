"""Online SAC refinement of each candidate. Simulation only.

Keep successes in the replay buffer. A decaying demonstration loss shares the
actor optimizer with the SAC objective. Nothing except the SAC model, manifest
and numeric results is needed for evaluation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from learning.five import CANDIDATES, config_for
from learning.five_actor import observations
from learning.single import _load, _save
from learning.single_env import SinglePolicyEnv


def seed_replay(model, env, folder, count):
    replay = model.replay_buffer
    successes = 0
    for file in sorted((folder/'demo').glob('*.npz'))[:count]:
        obs, _ = env.reset(seed=int(file.stem))
        with np.load(file) as data:
            actions = data['act']
        for a in actions:
            after, r, end, limit, info = env.step(a)
            replay.add(obs[None], after[None], a[None], np.array([r]),
                       np.array([end or limit]), [dict(**info, **{'TimeLimit.truncated': limit})])
            obs = after
            if end or limit:
                successes += int(info['success'])
                break
    return successes


class Checkpoints(BaseCallback):
    def __init__(self, folder, cfg, name, args):
        super().__init__()
        self.folder, self.cfg, self.name, self.args = folder, cfg, name, args
        self.episodes = 0
        self.successes = 0
        self.start = time.monotonic()

    def checkpoint(self, stem):
        _save(self.model, self.folder/(stem+'.zip'), self.cfg, kind="sac", candidate=self.name,
              demonstration_parent=self.args.parent, anchor=self.args.anchor,
              replay_episodes=self.args.replay, lr=self.args.lr,
              actor_lr=self.args.actor_lr, seed=CANDIDATES[self.name]['seed'],
              train_successes=self.successes, train_episodes=self.episodes)

    def _on_step(self):
        if self.locals['dones'][0]:
            row=self.locals['infos'][0]
            self.episodes += 1
            self.successes += int(row['success'])
            with (self.folder/(self.args.label+'.jsonl')).open('a') as f:
                f.write(json.dumps(dict(step=self.num_timesteps, elapsed_s=row['elapsed_s'],
                    episode=self.episodes,success=bool(row['success']),reason=row['termination_reason'],
                    lifted=bool(row['lifted']), carried=bool(row['carried']),placed=bool(row['placed'])))+'\n')
        if self.num_timesteps in (200, 500, 1000, 2000) or self.num_timesteps % 2500 == 0:
            print(self.name, self.num_timesteps, self.successes, '/', self.episodes,
                  'elapsed',round(time.monotonic()-self.start,1),flush=True)
            if self.num_timesteps < self.args.steps:
                self.checkpoint(f'{self.args.label}_{self.num_timesteps}')
        return True


def refine(args):
    name = args.name
    params = CANDIDATES[name]
    cfg = config_for(params)
    folder = args.root / name
    if (folder/(args.label+'.zip')).exists():
        raise ValueError('Choose a fresh output label')
    model = _load(folder/(args.parent+'.zip'),cfg,'cpu')
    teacher_env = SinglePolicyEnv(config=cfg,variant=params['variant'])
    env = SinglePolicyEnv(config=cfg,variant=params['variant'],dropout_probability=args.dropout)
    try:
        model.set_env(env)
        model.set_random_seed(params['seed']+30000)
        model.learning_rate=args.lr
        model._setup_lr_schedule()
        model.learning_starts=0
        x, y = observations(folder, args.extra.split(',') if args.extra else [])
        successes=seed_replay(model,teacher_env,folder,args.replay)
        print(name,'seed replay',successes,'/',args.replay,model.replay_buffer.size(),flush=True)
        cb=Checkpoints(folder,cfg,name,args)
        # Add the BC loss gradient *after* the SAC actor backward pass but
        # before Adam computes the single combined update. Q networks use SAC.
        def add_bc(opt, _args, _kwargs):
            for group in opt.param_groups:
                group['lr']=args.actor_lr
            if args.anchor <= 0:
                return
            idx=torch.randint(len(x),(192,))
            strength=args.anchor * max(0.25,1.-model.num_timesteps/args.steps)
            bc = (model.actor(x[idx],deterministic=True)-y[idx]).square().mean()
            (strength*bc).backward()
        handle=model.actor.optimizer.register_step_pre_hook(add_bc)
        try:
            model.learn(total_timesteps=args.steps,callback=cb)
        finally:
            handle.remove()
        cb.checkpoint(args.label)
        print(name,'complete',args.label,model.num_timesteps,model._n_updates,flush=True)
    finally:
        env.close()
        teacher_env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=CANDIDATES)
    p.add_argument('--root',type=Path,default=Path('runs/five'))
    p.add_argument('--parent',default='guided')
    p.add_argument('--label',default='rl')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--replay',type=int,default=40)
    p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--actor-lr',type=float,default=0.000005)
    p.add_argument('--anchor',type=float,default=15.)
    p.add_argument('--extra',default='perturbed')
    p.add_argument('--dropout',type=float,default=0.)
    opts=p.parse_args()
    torch.set_num_threads(1)
    refine(opts)

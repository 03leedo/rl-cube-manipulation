"""Fit demonstration policies with feature scaling folded into the first layer."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from learning.five import CANDIDATES, config_for
from learning.single import _save
from learning.single_env import SinglePolicyEnv


def observations(directory, extra):
    paths = sorted((directory / 'demo').glob('*.npz'))
    paths += [directory/(suffix+'.npz') for suffix in extra]
    obs, actions = [], []
    for path in paths:
        with np.load(path) as data:
            obs.append(data['obs'])
            actions.append(data['act'])
    return torch.from_numpy(np.concatenate(obs)).float(), torch.from_numpy(np.concatenate(actions)).float()


def actor_fit(name, directory, output, extra, epochs, noise, seed_offset):
    params = CANDIDATES[name]
    cfg = config_for(params)
    x,y = observations(directory, extra)
    seed = params['seed'] + seed_offset
    env = SinglePolicyEnv(config=cfg, variant=params['variant'])
    try:
        model = SAC('MlpPolicy',env,policy_kwargs=dict(net_arch=dict(pi=[256,256,128],qf=[128,128])),
                    learning_rate=0.0001, ent_coef=0.0001, gamma=0.995,
                    buffer_size=80000, seed=seed, learning_starts=0, device='cpu')
        actor = model.actor
        # Keep the original units at inference. During fit give millimetre
        # displacements comparable influence to gripper state and joint speed.
        multiply = torch.tensor([4., .6,.6,.6,4., .55,.55,.55,.55,.55,
                                1.,1.,12.,.8, 18.,18.,.55,.55, 9.,9.,.3,.2,
                                .45,.45,.45,.45,.40])
        mean = x.mean(0)
        scaled = (x-mean)*multiply
        # Sensor jitter, joint pose variation and imperfect previous actions.
        jitter = noise * torch.tensor([.004,.040,.040,.040,.003,.04,.04,.04,.04,.04,
                                       .002,.002,.001,.02,.0015,.0015,.008,.008,
                                       .001,.001,.01,.04,.065,.065,.065,.065,.05]) * multiply
        weight = torch.tensor([1.,1.,1.,1.,.8])
        opt = torch.optim.Adam(actor.parameters(), lr=.001)
        batch_size = 256
        start = time.monotonic()
        for epoch in range(epochs):
            lr = .00008 + .00092 * (.5 + .5 * np.cos(epoch*np.pi / epochs))
            opt.param_groups[0]['lr'] = lr
            for idx in torch.randperm(len(x)).split(batch_size):
                batch = scaled[idx]
                obs = batch + torch.randn_like(batch) * jitter
                out = actor(obs,deterministic=True)
                loss = ((out-y[idx]).square()*weight).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if (epoch+1)%25==0:
                print(name,epoch+1, 'mse',round(loss.item(),5),round(time.monotonic()-start,1),flush=True)
        with torch.no_grad():
            first = actor.latent_pi[0]
            first.weight.mul_(multiply[None,:])
            first.bias.sub_(first.weight @ mean)
            actor.log_std.weight.zero_()
            actor.log_std.bias.fill_(-3.6)
            mse = sum((actor(x[i],deterministic=True)-y[i]).square().sum().item()
                      for i in torch.arange(len(x)).split(batch_size))/y.numel()
        _save(model,directory/(output+'.zip'),cfg,kind='imitation',seed=seed,source=extra,samples=len(x),
              epochs=epochs,mse=mse,observation_jitter=noise)
        print(name, 'actor', output, len(x), 'mse', round(mse,6),flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=CANDIDATES)
    p.add_argument('--root', type=Path, default=Path('runs/five'))
    p.add_argument('--extra', default='perturbed')
    p.add_argument('--output', default='guided')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--noise',type=float,default=1.)
    p.add_argument('--seed-offset',type=int,default=121)
    args=p.parse_args()
    torch.set_num_threads(1)
    actor_fit(args.name, args.root/args.name, args.output, args.extra.split(',') if args.extra else [],
              args.epochs, args.noise, args.seed_offset)

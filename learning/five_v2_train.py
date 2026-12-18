"""Adapt each released 27x5 SAC actor to low-pitch demonstrations and MuJoCo rewards."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from learning.env import load_config
from learning.five import CANDIDATES
from learning.five_actor import observations
from learning.five_v2_data import lab_config, PROFILES
from learning.single import _load, _save
from learning.single_env import SinglePolicyEnv
from robot.single import validate_manifest


def transform(x):
    # Pitch is a linear combination of the existing joint inputs. Folding
    # this change of basis into layer 1 keeps the 27x5 inference interface.
    mean = x.mean(0)
    matrix = torch.diag(torch.tensor([4., .7, .7, 8., 4., .55, .55, .55, .55, .55,
                                      1., 1., 12., .8, 18., 18., .55, .55, 9., 9., .3, .2,
                                      .45, .45, .45, .45, .4]))
    matrix[3, 1:3] = matrix[3, 3]
    return mean, matrix


@torch.no_grad()
def unfold(first, mean, matrix):
    first.bias.add_(first.weight @ mean)
    first.weight.copy_(first.weight @ torch.linalg.inv(matrix))


@torch.no_grad()
def fold(first, mean, matrix):
    first.weight.copy_(first.weight @ matrix)
    first.bias.sub_(first.weight @ mean)


def fit(model, x, y, lab_start, epochs, retain, noise, restart=False):
    actor = model.actor
    # Retain the previous policy's behaviour on previously learned domains.
    with torch.no_grad():
        for i in range(0, lab_start, 512):
            end = min(i+512,lab_start)
            y[i:end] = torch.lerp(y[i:end], actor(x[i:end], deterministic=True), retain)
    mean, matrix = transform(x)
    first = actor.latent_pi[0]
    if restart:
        for layer in [*actor.latent_pi, actor.mu]:
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
    else:
        unfold(first, mean, matrix)
    scaled = (x-mean) @ matrix.T
    jitter = noise * torch.tensor([.004,.022,.022,.006,.004,.035,.035,.035,.035,.035,
                                   .0015,.0015,.001,.015,.001,.001,.007,.007,
                                   .001,.001,.01,.04,.045,.045,.045,.04,.04])
    # Jitter on transformed pitch is independent of shoulder/elbow noise.
    jitter = jitter * matrix.diag()
    weights = torch.tensor([1.,1.,1.,1.,.85])
    opt = torch.optim.Adam(actor.parameters(), lr=.0003)
    for epoch in range(epochs):
        rate = .00095 if restart else .00043
        opt.param_groups[0]['lr'] = .000035 + rate * (.5 + .5*math.cos(epoch*math.pi/epochs))
        for idx in torch.randperm(len(x)).split(384):
            b = scaled[idx]
            out = actor(b + torch.randn_like(b)*jitter, deterministic=True)
            loss = ((out - y[idx]).square()*weights).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (epoch+1)%20 == 0:
            print('epoch',epoch+1,'batch loss',round(float(loss.detach()),6),flush=True)
    fold(first,mean,matrix)
    with torch.no_grad():
        errors = torch.cat([(actor(x[i],deterministic=True)-y[i]).square().mean(1)
                            for i in torch.arange(len(x)).split(512)])
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(-3.8)
    return [round(float(z.mean()),7) for z in (errors[:lab_start],errors[lab_start:])]


class Log(BaseCallback):
    def __init__(self, folder, tag, meta, target_steps):
        super().__init__()
        self.folder, self.tag, self.meta = folder, tag, meta
        self.n = self.ok = 0
        self.target_steps = target_steps

    def save(self, suffix):
        _save(self.model, self.folder/f'{self.tag}{suffix}.zip', load_config(),
              **self.meta, episodes=self.n, successes=self.ok)

    def _on_step(self):
        if self.locals['dones'][0]:
            row = self.locals['infos'][0]
            self.n += 1
            self.ok += int(row['success'])
            with (self.folder/(self.tag+'.jsonl')).open('a') as stream:
                stream.write(json.dumps(dict(step=self.num_timesteps,
                    **{k:row[k] for k in ('success','lifted','carried','placed','termination_reason')}))+'\n')
        if self.num_timesteps in (200, 600, 1200, 2000) and self.num_timesteps < self.target_steps:
            self.save(f'_{self.num_timesteps}')
        return True


def dataset(folder, name, label):
    metadata = 'collection.json' if label == 'lab' else 'corners.json'
    note = json.loads((folder/metadata).read_text())
    if (note['name'] != name or note['pitch'] != load_config()['real']['tool_pitch_rad']
            or (label == 'lab' and tuple(note['profile']) != PROFILES[name])):
        raise ValueError('Mismatched demonstration source')
    with np.load(folder/(label+'.npz')) as data:
        x, y = [torch.from_numpy(data[k]).float() for k in ('obs','act')]
        if (data['seeds'].tolist() != note['seeds'] or len(data['lengths']) != len(note['seeds'])
                or sum(data['lengths']) != len(x) or x.shape != (note['samples'],27)
                or y.shape != (len(x),5) or not torch.isfinite(x).all()
                or not torch.isfinite(y).all() or y.abs().max() > 1):
            raise ValueError('Invalid demonstration data')
    return x, y, note


def train(args):
    name = args.name
    src, dst = args.source/name, args.root/name
    params = CANDIDATES[name]
    seed = params['seed'] + args.offset
    if list(dst.glob(args.tag+'*.zip')):
        raise ValueError('Use a new tag to keep the previous run')
    cfg = load_config()
    sha = validate_manifest(src/'policy.zip',cfg)['sha256']
    model = _load(src/'policy.zip', cfg, 'cpu')
    model.set_random_seed(seed)
    old_x, old_y = observations(src, ['perturbed', 'transfer'])
    new_x, new_y, note = dataset(dst,name,'lab')
    count = len(note['seeds'])
    corner_profile = None
    if args.corners:
        cx, cy, extra = dataset(dst,name,'corners')
        if set(extra['seeds']) & set(note['seeds']):
            raise ValueError('Overlapping demonstration episodes')
        count += len(extra['seeds'])
        corner_profile = extra['profile']
        new_x = torch.cat((new_x,cx))
        new_y = torch.cat((new_y,cy))
    x = torch.cat([old_x,new_x])
    y = torch.cat([old_y,new_y])
    errors = fit(model,x,y,len(old_x),args.epochs,args.retain,args.noise,args.restart)
    meta = dict(candidate=name, parent_sha256=sha, seed=seed, kind='sac', profile=PROFILES[name],
                lab_pitch_rad=cfg['real']['tool_pitch_rad'], lab_demos=count, lab_samples=len(new_x),
                original_samples=len(old_x), epochs=args.epochs, retain=args.retain,
                restart=args.restart, mse=errors, actor_lr=args.actor_lr, noise=args.noise,
                parent_updates=model._n_updates, tag=args.tag, anchor=args.anchor,
                corners=corner_profile)
    print(name,'fit',errors,flush=True)
    # Warm-start the critic and actor weights, use fresh optimizer moments.
    model.actor.optimizer.state.clear()
    model.critic.optimizer.state.clear()
    model.learning_rate = .00018
    model._setup_lr_schedule()
    model.learning_starts = 0
    model._n_updates = 0
    env = SinglePolicyEnv(config=lab_config(name),variant=params['variant'])
    try:
        model.set_env(env)
        model.set_random_seed(seed+1)
        cb = Log(dst,args.tag,meta,args.steps)
        def anchor(optimizer, _args, _kwargs):
            for group in optimizer.param_groups:
                group['lr'] = args.actor_lr
            idx = torch.randint(len(x),(256,))
            loss = (model.actor(x[idx],deterministic=True)-y[idx]).square().mean()
            (args.anchor*loss).backward()
        handle = model.actor.optimizer.register_step_pre_hook(anchor)
        try:
            model.learn(total_timesteps=args.steps, callback=cb)
        finally:
            handle.remove()
        cb.save('')
        print(name,'SAC',model._n_updates,cb.ok,'/',cb.n,flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=CANDIDATES)
    parser.add_argument('--source',type=Path,default=Path('runs/five'))
    parser.add_argument('--root',type=Path,default=Path('runs/five_v2'))
    parser.add_argument('--tag',default='adapt')
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--epochs',type=int,default=55)
    parser.add_argument('--offset',type=int,default=102000)
    parser.add_argument('--actor-lr',type=float,default=.000001)
    parser.add_argument('--anchor',type=float,default=100.)
    parser.add_argument('--noise',type=float,default=.9)
    parser.add_argument('--retain',type=float,default=.65)
    parser.add_argument('--restart',action='store_true')
    parser.add_argument('--corners',action='store_true')
    opts=parser.parse_args()
    if opts.steps < 1 or opts.epochs < 1 or not 0 <= opts.retain <= 1:
        parser.error('Require positive training lengths and retain in [0,1]')
    torch.set_num_threads(1)
    train(opts)

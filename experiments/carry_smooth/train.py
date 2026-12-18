"""Transfer the original SAC policy's task behavior while reducing Z oscillation.

The low-pass target and the carry mask exist ONLY in the training objective.
The exported checkpoint is a standard 34-input, 5-output SAC policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from experiments.carry_smooth.rollout import PARENT, BASE_HASH, cases, sha


def smooth_labels(actions, window):
    """Denoise vertical increments, leaving lift and release supervision intact."""
    labels = np.array(actions, copy=True)
    weight = np.zeros(len(labels), dtype=np.float32)
    if window is not None:
        lo, hi = window
        if not 0 <= lo < hi <= len(actions):
            raise ValueError('bad transport window')
        u = np.arange(-6, 7)
        kernel = np.exp(-.5 * (u / 3.) ** 2)
        filtered = np.convolve(np.pad(actions[:, 2], 6, mode='edge'), kernel / kernel.sum(), mode='valid')
        labels[lo:hi, 2] = filtered[lo:hi]
        weight[lo:hi] = 1.
    return labels, weight


def dataset(folder):
    info = json.loads((folder / 'model.json').read_text())
    if info['split'] != 'train' or info['sha256'] != BASE_HASH or sha(PARENT) != BASE_HASH:
        raise ValueError('Use only the baseline training split')
    entries = [json.loads(line) for line in (folder / 'results.jsonl').read_text().splitlines()]
    expected = list(cases('train', info['seeds']))
    if len(entries) != len(expected) or not all(
            all(row[k] == v for k, v in case.items()) for row, case in zip(entries, expected)):
        raise ValueError('Incomplete or mixed training cases')
    arrays = []
    for row in entries:
        with np.load(folder / f"{row['profile']}_{row['seed']}.npz") as data:
            act = data['actions']
            # Failed rollouts supply reward transitions for SAC, not imitation labels.
            labels, carry = smooth_labels(act, row['window'] if row['success'] else None)
            previous = np.vstack((np.zeros(5), act[:-1]))
            change = np.square(act[:, 2] - previous[:, 2])
            # Additional cost on alternating vertical commands when holding the object.
            penalty = .035 * change * data['held']
            arrays.append((data['obs'], act, data['next_obs'], data['rewards'] - penalty,
                           data['terminal'], labels, carry, np.full(len(act), row['success'])))
    merged = [np.concatenate(col).astype(np.float32) for col in zip(*arrays)]
    if not all(np.isfinite(col).all() for col in merged) or merged[6].sum() < 10:
        raise ValueError('Missing successful carries or non-finite data')
    return merged


@torch.no_grad()
def fit_head(actor, obs, labels, carry, keep):
    """Ridge regression on the actor's final Z logit, keeping the other rows frozen."""
    h = actor.latent_pi(obs)
    features = torch.cat((h, torch.ones(len(h), 1)), dim=1).double()
    prior = torch.cat((actor.mu.weight[2], actor.mu.bias[2:3])).double()
    center = carry[:, None].double()
    target = torch.atanh(labels[:, 2].double().clamp(-.985, .985))
    residual = (target - features @ prior) * center[:, 0]
    scale = (1 - center) * keep + center
    gram = features.T @ (features * scale)
    adjustment = torch.linalg.solve(gram + 2. * torch.eye(len(prior), dtype=gram.dtype),
                                    features.T @ residual)
    return prior.float(), adjustment.float()


@torch.no_grad()
def replace_z(actor, weights):
    actor.mu.weight[2].copy_(weights[:-1])
    actor.mu.bias[2].copy_(weights[-1])


def tune(model, arrays, steps):
    """Offline SAC with a small actor step and an imitation anchor for stability."""
    obs, act, nxt, reward, done, _, carry, success = arrays
    assert model.replay_buffer.n_envs == 1
    for i in range(len(obs)):
        model.replay_buffer.add(obs[i], nxt[i], act[i], reward[i], done[i], [{}])
    states = torch.from_numpy(obs)
    anchors = torch.where(torch.from_numpy(success) > 0)[0]
    focus = torch.where(torch.from_numpy(carry) > 0)[0]
    with torch.no_grad():
        reference = model.actor(states, deterministic=True)
    model.actor.optimizer.state.clear()
    model.critic.optimizer.state.clear()
    model.set_logger(configure(folder=None, format_strings=[]))
    model.learning_rate = .0001
    model._setup_lr_schedule()

    def keep_behavior(opt, args, kwargs):
        for group in opt.param_groups:
            group['lr'] = 2e-6
        idx = torch.cat([pool[torch.randint(len(pool), (128,))] for pool in (anchors, focus)])
        loss = (model.actor(states[idx], deterministic=True) - reference[idx]).square().mean()
        (120. * loss).backward()

    handle = model.actor.optimizer.register_step_pre_hook(keep_behavior)
    try:
        model.train(gradient_steps=steps, batch_size=256)
    finally:
        handle.remove()
    model.actor.eval()


def train(folder, dest, steps):
    torch.set_num_threads(1)
    torch.manual_seed(1219)
    np.random.seed(1219)
    arrays = dataset(folder)
    obs, act, _, _, _, labels, carry, good = map(torch.from_numpy, arrays)
    model = SAC.load(PARENT, device='cpu', n_envs=1, buffer_size=len(obs) + 1)
    model.set_random_seed(1219)
    model.actor.eval()
    ok = good > 0
    base, delta = fit_head(model.actor, obs[ok], labels[ok], carry[ok], .08)
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(parent=BASE_HASH, seed=1219, transitions=len(obs),
                transport_examples=int(carry.sum()), original_updates=model._n_updates)

    def save(name, scale, updates):
        with torch.no_grad():
            out = model.actor(obs, deterministic=True)
        if not torch.isfinite(out).all():
            raise ValueError('Non-finite action')
        path = dest / name
        path.mkdir()
        model.save(path / 'policy_final.zip', exclude=['demos'])
        meta_run = dict(**meta, scale=scale, offline_sac_updates=updates, keep=.08,
                        sha256=sha(path / 'policy_final.zip'),
                        z_rmse=float((out[carry > 0, 2] - labels[carry > 0, 2]).square().mean().sqrt()))
        (path / 'training.json').write_text(json.dumps(meta_run, indent=2, allow_nan=False))
        print(name, meta_run, flush=True)

    for scale, name in [(.65, 'mild'), (1., 'full')]:
        replace_z(model.actor, base + scale*delta)
        save(name, scale, 0)
    tune(model, arrays, steps)
    save('anchored', 1., steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('runs/carry/data/free_sac_56_mix'))
    parser.add_argument('--dest', type=Path, default=Path('runs/carry/models'))
    parser.add_argument('--steps', type=int, default=600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    train(args.data, args.dest, args.steps)

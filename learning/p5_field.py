"""Offline robustness fine-tuning of the P5 SAC actor on successful low-pitch demos.

There are no new action rules at inference. Failed robot commands are not labels.
Run from the project root with python -m learning.p5_field --help.
"""
import argparse
import math
from pathlib import Path

import torch

from learning.env import load_config
from learning.five_v2_train import dataset, transform, unfold, fold
from learning.single import _load, _save
from robot.single import validate_manifest


def augment(x, pan_shift):
    """Randomize geometry and tracking error without changing the task-space label."""
    z = x.clone()
    n = len(z)
    # At the same grasp position the real wrist sits farther to the -Y side.
    # Preserve Cartesian measurements, randomize the redundant joint representation.
    z[:, 0] += (pan_shift * torch.rand(n) + .006 * torch.randn(n)) / math.pi
    tilt = .025 * torch.randn(n)
    shoulder = .12 * torch.randn(n)
    elbow = .035 * torch.randn(n)
    z[:, 1:4] += torch.stack((shoulder, elbow, tilt-shoulder-elbow), 1) / math.pi
    # Quasi-static and slow feedback is common even when the previous request was large.
    z[:, 5:10] *= torch.rand(n, 1).square()
    z[:, 5:10] += .018 * torch.randn(n, 5)
    z[:, 13] += .09 * torch.randn(n)
    z[:, 21] += .06 * torch.rand(n)
    z[:, 22:26] += .35 * torch.randn(n, 4)
    # Extra low, open-hand examples while tracking a lateral approach.
    # No change to the near-cube descent or contact labels.
    far = (x[:, 14:16].norm(dim=1) > .06) & (x[:, 12] > .21)
    z[far, 12] -= .09 * torch.rand(int(far.sum()))
    return z.clamp_(-1, 1)


def train(demos, parent, output, epochs, seed):
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config()
    digest = validate_manifest(parent, cfg)['sha256']
    model = _load(parent, cfg, 'cpu')
    model.set_random_seed(seed)
    x, y, note = dataset(demos, 'P5', 'lab')
    if note['name'] != 'P5' or len(note['seeds']) != 240:
        raise ValueError('expected 240 successful P5 lab demonstrations')
    # The first approach must remain feasible even when velocities are near zero.
    # Oversample those observations, while anchoring the complete original task.
    active = torch.where((x[:, 13] > .6) & (x[:, 26] >= 0) & (x[:, 10] < .68))[0]
    if not len(active):
        raise ValueError('no approach examples')
    sim_x, _, sim_z = cfg['model']['grasp_center_offset_m']
    real_x, _, real_z = cfg['real']['gripper_frame_to_grasp_center']
    delta = math.hypot(-sim_z-real_x, sim_x-real_z)
    pan_shift = delta / .20
    actor = model.actor
    with torch.no_grad():
        anchor = torch.cat([actor(row, deterministic=True) for row in x.split(512)])
    mean, matrix = transform(x)
    first = actor.latent_pi[0]
    unfold(first, mean, matrix)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.00022)
    for epoch in range(epochs):
        optimizer.param_groups[0]['lr'] = .000025 + .0002 * (.5 + .5*math.cos(epoch*math.pi/epochs))
        for batch in torch.randperm(len(x)).split(256):
            k = active[torch.randint(len(active), (len(batch),))]
            z = torch.cat((x[batch], augment(x[k], pan_shift)))
            target = torch.cat((anchor[batch], y[k]))
            result = actor((z - mean) @ matrix.T, deterministic=True)
            prior, adaptation = (result-target).square().chunk(2)
            loss = 3 * prior.mean() + adaptation.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    fold(first, mean, matrix)
    model.actor.optimizer.state.clear()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError('non-finite actor')
    output.parent.mkdir(parents=True, exist_ok=True)
    _save(model, output, cfg, parent_sha256=digest, kind='sac_actor_imitation',
          candidate='P5', seed=seed, lab_demos=len(note['seeds']), epochs=epochs,
          lab_pitch_rad=note['pitch'], approach_examples=len(active),
          pan_shift_rad=pan_shift, physical_validation=False)
    print(output, validate_manifest(output, cfg)['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demos', type=Path, default=Path('runs/five_v2/P5'))
    parser.add_argument('--parent', type=Path, default=Path('runs/five_v2/P5/policy.zip'))
    parser.add_argument('--output', type=Path, default=Path('runs/field_1218/P5/policy.zip'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1218)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.suffix != '.zip':
        parser.error('use positive epochs and a .zip output')
    torch.set_num_threads(1)
    train(args.demos, args.parent, args.output, args.epochs, args.seed)

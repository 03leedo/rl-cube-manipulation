"""Compare SAC actors on fixed real observations and small paired MuJoCo trials.

Run with python -m scripts.p5_compare MODEL... . Never connects to a robot.
Replaying frozen histories is a sensitivity test, not a closed-loop trajectory.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from learning.env import load_config
from learning.five_refine import ALIGNED
from learning.single import _load
from learning.single_env import SinglePolicyEnv
from robot.adapter import JOINTS, PACKAGE, read_yaml
from robot.single import validate_manifest


def sessions(root):
    for path in sorted(root.glob('single_real_P5_*/control.jsonl')):
        with path.open(encoding='utf-8') as stream:
            rows = [row for row in map(json.loads, stream) if row['event'] == 'policy_sample']
        if rows:
            yield path.parent.name, rows


def replay(actor, rows):
    obs = np.array([r['observation'] for r in rows], dtype=np.float32)
    actions = actor.predict(obs, deterministic=True)[0]
    index = next((i for i, r in enumerate(rows) if r['action'][4] < 0), None)
    end = len(rows) if index is None else index+1
    history = obs[:end].copy()
    output = []
    for i, entry in enumerate(history):
        if i:
            entry[-5:] = output[-1]
        output.append(actor.predict(entry, deterministic=True)[0])
    output = np.asarray(output)
    return dict(samples=len(rows), first_negative_grip=index,
                recorded_history_error_max=float(abs(actions-np.asarray([r['action'] for r in rows])).max()),
                at_close=None if index is None else actions[index].tolist(),
                prefix_len=end, recursive_negative_grip=int((output[:,4] < 0).sum()),
                recursive_positive_z=int((output[:,2] > 0).sum()),
                recursive_last=output[-1].tolist())


def simulate(model, cfg, initial, seed_start, count, slow):
    sim = deepcopy(cfg)
    sim['model']['ik']['fixed_joint_pitch_rad'] = sim['real']['tool_pitch_rad']
    env = SinglePolicyEnv(config=sim)
    # Limit changes in actuator setpoints, keeping gravity, contacts and the
    # original episode duration. This stress case does not simulate the G15 driver.
    if slow:
        send = env.robot.command
        speeds = read_yaml(PACKAGE / 'config' / 'joints.yaml')['max_vel_rad_s']
        step = env.dt * np.array([speeds[name] for name in JOINTS])

        def limited(q):
            old = env.data.ctrl[env.robot.actuators].copy()
            return send(old + np.clip(q-old, -step, step))

        env.robot.command = limited
    env.initial_qpos[:5] = initial
    results = []
    try:
        for seed in range(seed_start, seed_start + count):
            obs, _ = env.reset(seed=seed)
            close = None
            while True:
                action = model.predict(obs, deterministic=True)[0]
                if action[4] < 0 and close is None:
                    close = dict(tick=env._ticks, xy_mm=float(np.linalg.norm(obs[14:16])*250),
                                 z_mm=float(obs[12]*250))
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    results.append(dict(seed=seed, first_close=close, **{k:info[k] for k in
                        ('ever_grasped','lifted','carried','placed','success','termination_reason','ticks')}))
                    break
    finally:
        env.close()
    return dict(trials=count, grasped=sum(int(r['ever_grasped']) for r in results),
                success=sum(int(r['success']) for r in results), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+', type=Path)
    parser.add_argument('--records', type=Path, default=Path('records'))
    parser.add_argument('--count', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3200)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.count < 0 or (args.out and args.out.exists()):
        parser.error('provide a nonnegative count and a fresh output path')
    torch.set_num_threads(1)
    cfg = load_config()
    cases = dict(sessions(args.records))
    if not cases:
        parser.error('no recorded P5 policy samples')
    initial_name = 'single_real_P5_20261218_001507'
    if args.count and initial_name not in cases:
        parser.error('speed-limited simulation requires the 001507 start sample')
    report = {}
    for path in args.models:
        actor = _load(path, cfg, 'cpu')
        entry = dict(sha256=validate_manifest(path, cfg)['sha256'], replay={})
        for name, rows in cases.items():
            r = entry['replay'][name] = replay(actor, rows)
            if rows[0]['model_sha256'] == entry['sha256'] and r['recorded_history_error_max'] > 1e-4:
                raise ValueError(f'recorded action mismatch in {name}')
            print(path, name[-6:], 'close action', np.round(r['at_close'], 2) if r['at_close'] else '-',
                  'recursive negative grip / positive z / ticks', r['recursive_negative_grip'],
                  r['recursive_positive_z'], r['prefix_len'], flush=True)
        if args.count:
            initial = cases[initial_name][0]['q'][:5]
            for mode, q, slow in [('nominal',ALIGNED,False),('field_start_limited',initial,True)]:
                result = entry[mode] = simulate(actor, cfg, q, args.seed, args.count, slow)
                print(path, mode, result['grasped'], result['success'], '/', args.count, flush=True)
        report[str(path)] = entry
    if args.out:
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False, default=lambda v:v.item())


if __name__ == '__main__':
    main()

"""Compare the two deployed G15 policies with the same MuJoCo physics and placements."""
import argparse
from pathlib import Path

import torch

from learning.env import load_config
from learning.evaluate import load_sac, make_env, run_trial
from robot.adapter import policy_config, read_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[9])
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = Path('config.yaml')
    base = load_config(config)
    # Training noise differs between the snapshots. Evaluate both without added noise.
    base['training']['observation_noise'] = dict(cube_xy_bias_std_m=0., cube_xy_std_m=0.,
                                                cube_yaw_std_rad=0.)
    for path in (Path('policies/policy_final.zip'), Path('policies/descend_ftpc_n_s12/policy.zip')):
        cfg = policy_config(base, config, path)
        snapshot = read_yaml(path.with_name('config_resolved.yaml'))
        for key in ('task', 'observation', 'control', 'model'):
            if snapshot[key] != cfg[key]:
                raise ValueError(f'{path} configuration mismatch: {key}')
        policy = load_sac(path)
        env = make_env(cfg, 'smooth')
        successes = 0
        try:
            for seed in args.seeds:
                info, _ = run_trial(env, policy, seed)
                successes += int(info['success'])
                print(f"{path} seed={seed} {info['termination_reason']} "
                      f"{info['stage']} {info['elapsed_s']:.2f}s IK_reject={info['ik_reject_count']}")
        finally:
            env.close()
        print(f'{path} {successes}/{len(args.seeds)}')


if __name__ == '__main__':
    main()

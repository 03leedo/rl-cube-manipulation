"""Check the first G15 action on two archived poses and eight fixed cube placements.

Run from g15 with trusted model files. This never starts ROS or a simulator.
    python -B scripts/five_v2_ik.py --models runs/five_v2 --out results/v2_ik.csv
"""
import argparse
import csv
import os
from pathlib import Path
import sys
from zipfile import BadZipFile


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'

from robot.adapter import Arm, forward_matrix, read_yaml
from robot.single_runtime import SinglePolicy
from scripts.five_first_step import AGE_S, POSES, ROOT, first_command
from scripts.lab_five import POLICIES, PRESETS


# Test all four corners of a 6 mm square. Each yaw sign occurs twice, with
# one of each sign at either end of each axis. These are four samples, not
# an exhaustive test of a continuous tolerance region.
PLACEMENTS = {name: PRESETS[name] for name in 'ABCD'}
for index, (dx, dy, dyaw) in enumerate(((-3, -3, 3), (-3, 3, -3), (3, -3, -3), (3, 3, 3)), 1):
    x, y, yaw = PRESETS['D']
    PLACEMENTS[f'D{index}'] = (x + dx, y + dy, yaw + dyaw)

ACTION_FIELDS = ('action_x', 'action_y', 'action_z', 'action_roll', 'action_grip')
FIELDS = ('policy', 'model_sha256', 'pose', 'pitch_rad', 'placement', 'x_mm', 'y_mm',
          'yaw_deg', 'camera_age_s', 'ok', 'raw_max_joint_delta_rad', 'step_fraction',
          'max_joint_delta_rad', 'max_joint_limit_rad',
          *ACTION_FIELDS, 'gripper_rad', 'error')


def evaluate(models, config):
    """Load each verified policy once. first_command resets history for every input."""
    rows = []
    for name in POLICIES:
        arm = Arm(config)
        try:
            policy = SinglePolicy(arm, models / name / 'policy.zip')
            digest = policy.metadata['model_sha256']
        except (OSError, BadZipFile, ValueError, RuntimeError, KeyError) as exc:
            policy, digest, load_error = None, '', f'model: {exc}'
        for pose, angles in POSES.items():
            q = arm.feedback(angles)
            fk = forward_matrix(q[:5])[:3, 3]
            for label, point in PLACEMENTS.items():
                if policy is None:
                    result = dict(ok=False, error=load_error)
                else:
                    try:
                        result = first_command(policy, q, fk, point)
                    except (ValueError, ArithmeticError, RuntimeError) as exc:
                        result = dict(ok=False, error=str(exc))
                rows.append(dict(policy=name, model_sha256=digest, pose=pose,
                                 pitch_rad=float(sum(q[1:4])), placement=label,
                                 x_mm=point[0], y_mm=point[1], yaw_deg=point[2],
                                 camera_age_s=AGE_S, ok=int(result['ok']),
                                 raw_max_joint_delta_rad=result.get('raw_max_joint_delta_rad'),
                                 step_fraction=result.get('step_fraction'),
                                 max_joint_delta_rad=result.get('max_joint_delta_rad'),
                                 max_joint_limit_rad=config['model']['max_joint_delta_rad'],
                                 gripper_rad=result.get('gripper_rad'), error=result.get('error', ''),
                                 **dict(zip(ACTION_FIELDS, result.get('action', ())))))
    return rows


def write_csv(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def summarize(rows, stream):
    def score(subset):
        return f"{sum(r['ok'] for r in subset)}/{len(subset)}"

    def peak(group, field):
        values = [r[field] for r in group if r[field] is not None]
        return f'{max(values):.5f}' if values else '측정 불가'

    print('정책   실측 자세   목표 자세   D   D 주변   XYZ 축소   최대 관절 변화(요청 → 적용, rad)', file=stream)
    for policy in (*POLICIES, '전체'):
        group = [r for r in rows if policy == '전체' or r['policy'] == policy]
        scaled = sum(r['ok'] and r['step_fraction'] < 1 for r in group)
        peaks = f"{peak(group, 'raw_max_joint_delta_rad')} → {peak(group, 'max_joint_delta_rad')}"
        poses = [score([r for r in group if r['pose'] == pose]) for pose in ('measured', 'aligned')]
        centre = score([r for r in group if r['placement'] == 'D'])
        near = score([r for r in group if r['placement'] in ('D1', 'D2', 'D3', 'D4')])
        print(f'{policy:<6} {poses[0]:<10} {poses[1]:<10} {centre:<5} {near:<8} {scaled:<9} {peaks}', file=stream)
    print(f'첫 명령 통과 {score(rows)}. 실제 준비 자세와 후속 경로, 충돌, 파지 성공 여부는 검증하지 않습니다.',
          file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'runs/five_v2')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--out', type=Path, required=True, help='new .csv file, or - for stdout')
    args = parser.parse_args(argv)
    if args.out != Path('-') and (args.out.suffix.lower() != '.csv' or args.out.exists()):
        parser.error('--out must be a new .csv file or -')
    rows = evaluate(args.models, read_yaml(args.config))
    if args.out == Path('-'):
        write_csv(rows, sys.stdout)
        summarize(rows, sys.stderr)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', newline='', encoding='utf-8-sig') as stream:
            write_csv(rows, stream)
        summarize(rows, sys.stdout)
    return int(any(not r['ok'] for r in rows))


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raise SystemExit(main())

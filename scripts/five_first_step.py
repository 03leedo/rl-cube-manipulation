"""Read-only first-command check for five G15 policies. No ROS, physics or motors."""
import argparse
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'

from robot.adapter import Arm, forward_matrix, read_yaml, solve
from robot.ready import with_recorded_pose
from robot.single import decode_action
from robot.single_runtime import SinglePolicy
from scripts.lab_five import DEFAULTS, POLICIES, placement as parse_placement


# records/policy_real_20261216_082402/control.jsonl lines 267 and 6.
# The archived angles are test inputs only. Never copy them to a robot's ready-pose file.
POSES = {
    'measured': (0.14726215563702155, -0.9909515889741242, 1.4726215563702154,
                 0.11811652066719437, 1.5125050568552423, 0.6166602767300278),
    'aligned': (0.15033011721279282, -0.9648739155800683, 1.4557477677034734,
                0.06902913545485385, 1.5125050568552423, 0.6166602767300278),
}
AGE_S = .05


def first_command(policy, q, fk, placement):
    """Report the full request and the step accepted by the runtime separately."""
    x, y, yaw = placement
    cube = dict(x_m=x / 1000, y_m=y / 1000, yaw_rad=math.radians(yaw),
                bottom_z_m=policy.arm.surface)
    # Every placement starts with zero velocity and no previous action.
    policy.reset(q, fk, cube)
    sample = {}
    try:
        target, action = policy.command(q, fk, cube, True, AGE_S, sample)
    except ValueError as exc:
        if 'exceeds maximum joint step' not in str(exc):
            raise
        # A rejected command never returns a target. Recompute the deterministic
        # first action for diagnostics only, keeping the original rejection.
        pitch = policy.arm.pitch - policy.sag
        policy.reset(q, fk, cube)
        arm = policy.arm
        centre = fk + forward_matrix(q[:5])[:3, :3] @ arm.offset
        obs = policy.observer.observe(q, centre, (cube['x_m'], cube['y_m']), cube['yaw_rad'],
                                      True, AGE_S, None)
        action, _ = policy.model.predict(obs, deterministic=True)
        goal = decode_action(action, centre, q[4], policy.spec)
        solution = solve(q[:5], goal.xyz, pitch, offset=arm.offset, roll=goal.roll)
        return dict(ok=False, error=str(exc), action=action.tolist(),
                    raw_max_joint_delta_rad=float(max(abs(solution - q[:5]))),
                    max_joint_delta_rad=None, step_fraction=None)
    fraction = sample['step_fraction']
    peak = max(abs(a - b) for a, b in zip(sample['ik_solution'], q[:5]))
    raw_peak = peak
    if fraction < 1:
        # Compare against the same sag-corrected pitch, roll and calibrated tool.
        full = solve(q[:5], sample['desired_centre'], target.pitch,
                     offset=policy.arm.offset, roll=target.roll)
        raw_peak = max(abs(full - q[:5]))
    delta = [1000 * (a - b) for a, b in zip(sample['desired_centre'], sample['centre'])]
    return dict(ok=True, action=action.tolist(), max_joint_delta_rad=float(peak),
                raw_max_joint_delta_rad=float(raw_peak), step_fraction=fraction,
                raw_delta_xyz_mm=delta, delta_xyz_mm=[v * fraction for v in delta],
                delta_roll_rad=float(target.roll - q[4]), gripper_rad=target.gripper_rad,
                opened=target.opened, wrist_xyz_m=target.frame_xyz)


def check(args):
    cfg = read_yaml(args.config)
    if args.ready_pose:
        cfg = with_recorded_pose(cfg, args.ready_pose)
    arm = Arm(cfg)
    q = arm.ready_goal() if args.ready_pose else arm.feedback(POSES[args.pose])
    placements = dict(parse_placement(key) for key in args.placements)
    fk = forward_matrix(q[:5])[:3, 3]
    rows, hashes = [], {}
    for name in getattr(args, 'policies', POLICIES):
        path = args.models / name / args.checkpoint
        try:
            policy = SinglePolicy(arm, path)
            hashes[name] = policy.metadata['model_sha256']
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            rows.extend(dict(policy=name, placement=p, ok=False, error=str(exc)) for p in placements)
            continue
        for key, placement in placements.items():
            try:
                result = first_command(policy, q, fk, placement)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                result = dict(ok=False, error=str(exc))
            rows.append(dict(policy=name, placement=key, **result))
    return dict(pose=str(args.ready_pose) if args.ready_pose else args.pose,
                q_rad=q.tolist(), camera_age_s=AGE_S, placements_mm_deg=placements,
                gripper_frame_to_grasp_center=cfg['real']['gripper_frame_to_grasp_center'],
                model_sha256=hashes, checkpoint=args.checkpoint, max_joint_limit_rad=cfg['model']['max_joint_delta_rad'],
                checked=len(rows), passed=sum(r['ok'] for r in rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--models', type=Path, default=ROOT / 'runs/five')
    parser.add_argument('--policies', nargs='+', choices=POLICIES, default=POLICIES)
    parser.add_argument('--checkpoint', default='policy.zip', help='5D SAC filename under each P1..P5')
    poses = parser.add_mutually_exclusive_group()
    poses.add_argument('--pose', choices=POSES, default='measured',
                        help='12/16 ready_reached measurement or from_current_goal target')
    poses.add_argument('--ready-pose', type=Path, help='local YAML recorded with robot.ready_pose')
    parser.add_argument('--placements', nargs='+', default=list(DEFAULTS),
                        help='A B C D or name:X_mm:Y_mm:yaw_deg')
    parser.add_argument('--json', action='store_true', help='print full results to stdout')
    args = parser.parse_args()
    if Path(args.checkpoint).name != args.checkpoint or not args.checkpoint.endswith('.zip'):
        parser.error('--checkpoint must be a .zip filename')

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = check(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        pose = args.ready_pose or f'12/16 {args.pose}'
        print(f"{pose}  |  {args.checkpoint}  |  고정 입력, 가시 상태, 관측 지연 {AGE_S * 1000:.0f} ms")
        print(f"측정 자세 기울기 {sum(report['q_rad'][1:4]):.4f} rad")
        print('정책 배치  행동 [X, Y, Z, 손목 회전, 집게]                최대 관절 변화(요청 → 적용)  XYZ 적용률')
        for row in report['rows']:
            label = f"{row['policy']}    {row['placement']}"
            if 'action' in row:
                action = ', '.join(f'{x:+.3f}' for x in row['action'])
                applied = (f"{row['max_joint_delta_rad']:.4f} rad  {row['step_fraction']:.0%}  통과"
                           if row['ok'] else f"거부 ({row['error']})")
                print(f"{label}    [{action}]   {row['raw_max_joint_delta_rad']:.4f} → {applied}")
            else:
                print(f"{label}    실패  {row['error']}")
        print(f"첫 명령 IK 통과 {report['passed']}/{report['checked']}  |  "
              f"관절 변화 한도 {report['max_joint_limit_rad']} rad")
        print('실물 준비 자세, 이후 경로, 충돌, 파지, 성공 여부는 확인하지 않습니다.')
    return int(report['passed'] != report['checked'])


if __name__ == '__main__':
    raise SystemExit(main())

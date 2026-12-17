"""같은 초기 배치에서 main 기본 정책과 6차원 정책의 성공·소요 시간·실패를 비교한다."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from learning.arm import ArmEnv, ArmPolicy
from learning.env import PickPlaceEnv, load_config, resolve_path
from learning.evaluate import EDGE_CASE_PLACEMENTS, load_run, load_sac, run_trial, write_csv


def evaluate_group(job):
    name, group, run, holdout = job
    if name == "main":
        import torch

        torch.set_num_threads(1)
        cfg = load_config()
        policy = load_sac(resolve_path(cfg["real"]["model_path"]))
        factory = PickPlaceEnv
    else:
        path, cfg = load_run(run, "best")
        policy = ArmPolicy.load(path)
        factory = ArmEnv
    if group == "noise":
        # records/descend_noise_eval.py의 jitter+bias1 조건.
        cfg["training"]["observation_noise"] = dict(
            cube_xy_bias_std_m=.001, cube_xy_std_m=.00034, cube_yaw_std_rad=math.radians(1.95))
    placements = EDGE_CASE_PLACEMENTS if group == "edge" else None
    seeds = {"official": range(10), "dev": range(100, 130), "edge": range(8),
             "holdout": holdout, "noise": holdout}[group]
    env = factory(config=cfg)
    rows = []
    try:
        for seed in seeds:
            info, _ = run_trial(env, policy, seed, placements[seed] if placements else None)
            x, y = info["cube_position_m"][:2]
            rows.append(dict(policy=name, group=group, seed=seed, initial_x_m=info["initial_x_m"],
                             initial_y_m=info["initial_y_m"], initial_yaw_rad=info["initial_yaw_rad"],
                             success=int(info["success"]), elapsed_s=round(info["elapsed_s"], 4),
                             reason=info["termination_reason"], lifted=int(info["lifted"]),
                             released=int(info["released"]), supported=int(info["supported"]),
                             inside=int(info["bottom_inside"]), hold_s=round(info["hold_elapsed_s"], 4),
                             final_x_m=round(x, 6), final_y_m=round(y, 6),
                             ik_rejects=info["ik_reject_count"]))
    finally:
        env.close()
    print(f'{name} {group}: {sum(r["success"] for r in rows)}/{len(rows)}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="policies/arm_rl")
    parser.add_argument("--augmented-run", help="추가 학습한 정책도 같은 배치로 검사")
    parser.add_argument("--angle-run", help="각도 표현을 학습한 정책도 같은 배치로 검사")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--holdout-start", type=int, default=300)
    args = parser.parse_args()
    if not 300 <= args.holdout_start <= 9900:
        parser.error("use seeds between the selection and training ranges (300..9999)")
    if args.output.exists():
        parser.error("choose a new output file")
    groups = ("holdout", "noise", "dev", "edge", "official")
    holdout = range(args.holdout_start, args.holdout_start + 100)
    models = {"main": None, "arm": args.run}
    if args.augmented_run:
        models["augmented"] = args.augmented_run
    if args.angle_run:
        models["angle"] = args.angle_run
    jobs = [(name, group, run, holdout) for group in groups for name, run in models.items()]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for batch in pool.map(evaluate_group, jobs) for row in batch]

    def placements(name):
        return [(r["group"], r["seed"], r["initial_x_m"], r["initial_y_m"], r["initial_yaw_rad"])
                for r in rows if r["policy"] == name]

    if any(placements("main") != placements(name) for name in models):
        raise ValueError("initial placements differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()

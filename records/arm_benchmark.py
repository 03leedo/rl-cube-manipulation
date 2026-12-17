"""같은 초기 배치에서 main 기본 정책과 6차원 정책의 성공·소요 시간·실패를 비교한다."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from learning.arm import arm_config
from learning.env import PickPlaceEnv, load_config, resolve_path
from learning.evaluate import (EDGE_CASE_PLACEMENTS, load_model, load_run, load_sac, make_env,
                               run_trial, write_csv)


def evaluate_group(job):
    name, group, run, holdout = job
    if name in ("main", "arm_sac"):
        import torch

        torch.set_num_threads(1)
    if name == "main":
        cfg = load_config()
        policy = load_sac(resolve_path(cfg["real"]["model_path"]))
    else:
        path, cfg = load_run(run, "final" if name == "arm_sac" else "best")
        policy = load_model(path)
    if group == "noise":
        # records/descend_noise_eval.py의 jitter+bias1 조건.
        cfg["training"]["observation_noise"] = dict(
            cube_xy_bias_std_m=.001, cube_xy_std_m=.00034, cube_yaw_std_rad=math.radians(1.95))
    placements = EDGE_CASE_PLACEMENTS if group == "edge" else None
    seeds = {"official": range(10), "dev": range(100, 130), "edge": range(8),
             "holdout": holdout, "noise": holdout}[group]
    env = PickPlaceEnv(config=cfg) if name == "main" else make_env(cfg, cfg["effective"]["variant"])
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
    parser.add_argument("--run", help="기본 6차원 정책 (기본값 policies/arm_rl)")
    parser.add_argument("--augmented-run", help="추가 학습한 정책도 같은 배치로 검사")
    parser.add_argument("--angle-run", help="각도 표현을 학습한 정책도 같은 배치로 검사")
    parser.add_argument("--sac-run", help="집기 방향 SAC와 해당 SAC의 고정 원본만 비교")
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
    if args.sac_run:
        if args.run or args.augmented_run or args.angle_run:
            parser.error("--sac-run compares the frozen base and its residual model only")
        path, config = load_run(args.sac_run, "final")
        if config["effective"]["variant"] != "arm_sac":
            parser.error("--sac-run requires a grasp SAC run")
        original = config["effective"]["base"]
        base_path, base_config = load_run(original, "best")
        base = load_model(base_path)
        frozen = load_model(path).grasp.base
        if (arm_config(config) != arm_config(base_config) or base.yaw_center != frozen.yaw_center
                or base.ticks_per_bin != frozen.ticks_per_bin or not np.array_equal(base.weights, frozen.weights)):
            parser.error("the original policy or simulation settings differ from the frozen base")
        models = {"base": original, "arm_sac": args.sac_run}
    else:
        models = {"main": None, "arm": args.run or "policies/arm_rl"}
        if args.augmented_run:
            models["augmented"] = args.augmented_run
        if args.angle_run:
            models["angle"] = args.angle_run
    # 오래 걸리는 100회 배치는 여러 프로세스가 나눠서 실행한다.
    jobs = []
    for group in groups:
        chunks = [holdout]
        if args.sac_run and group in ("holdout", "noise"):
            chunks = [holdout[i:i+25] for i in range(0, len(holdout), 25)]
        jobs.extend((name, group, run, chunk) for name, run in models.items() for chunk in chunks)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for batch in pool.map(evaluate_group, jobs) for row in batch]

    def placements(name):
        return [(r["group"], r["seed"], r["initial_x_m"], r["initial_y_m"], r["initial_yaw_rad"])
                for r in rows if r["policy"] == name]

    reference = placements(next(iter(models)))
    if any(reference != placements(name) for name in models):
        raise ValueError("initial placements differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()

"""같은 MuJoCo 배치에서 닫기 결정 순간의 XY 참값 오차와 전체 작업 성공을 비교한다."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from learning.env import ObservationNoise, PickPlaceEnv, load_config, resolve_path
from learning.evaluate import EDGE_CASE_PLACEMENTS, load_sac, write_csv
from learning.train_descend_xy import SOURCE


# records/descend_noise_eval.py의 정지 큐브 실측 흔들림과 가정한 회차별 보정 오차
CASES = {
    "clean": ObservationNoise(),
    "bias1": ObservationNoise(0.001, 0.00034, math.radians(1.95)),
    "bias2": ObservationNoise(0.002, 0.00034, math.radians(1.95)),
}


def trial(env, model, seed, placement=None):
    obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
    error = None
    while True:
        before = info
        action = model.predict(obs, deterministic=True)[0]
        obs, _, done, truncated, info = env.step(action)
        # step은 CLOSE/LIFT를 한 번에 진행한다. 전환을 결정한 측정은 직전 관측이다.
        if before["stage"] == "ALIGN_DESCEND" and "CLOSE" in info["stage_entry_times_s"]:
            error = math.dist(before["eef_position_m"][:2], before["cube_position_m"][:2]) * 1000
        if done or truncated:
            break
    goal = env.config["task"]["goal_center_xy_m"]
    return dict(seed=seed, close_mm=round(error, 6) if error is not None else None,
                final_mm=round(math.dist(info["cube_position_m"][:2], goal) * 1000, 6),
                success=int(info["success"]), reason=info["termination_reason"],
                ik_rejects=info["ik_reject_count"], seconds=round(info["elapsed_s"], 3))


def batch(job):
    name, path, case, noise, seeds = job
    torch.set_num_threads(1)
    # 두 모델 모두 원본과 동일한 장면·제어값·마찰·종료 조건을 사용한다.
    cfg = load_config(resolve_path(SOURCE).with_name("config_resolved.yaml"))
    env = PickPlaceEnv(config=cfg, variant="smooth")
    env.observation_noise = CASES[noise]
    try:
        model = load_sac(path)
        return [dict(model=name, case=case, **trial(env, model, seed, placement))
                for seed, placement in seeds]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="policies/descend_xy_sac/policy_final.zip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--seed-start", type=int, default=3000)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    if args.validation:
        cases = [(k, k, [(s, None) for s in range(1100, 1132)]) for k in ("clean", "bias1")]
    else:
        cases = [("official", "clean", [(s, None) for s in range(10)]),
                 ("edge", "clean", list(enumerate(EDGE_CASE_PLACEMENTS, 1000)))]
        cases.extend((k, k, [(s, None) for s in range(args.seed_start, args.seed_start + 100)])
                     for k in CASES)
    jobs = [(name, resolve_path(path), case, noise, seeds[i:i+10])
            for case, noise, seeds in cases
            for name, path in (("original", SOURCE), ("xy_sac", args.model))
            for i in range(0, len(seeds), 10)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(batch, jobs) for row in group]
    write_csv(out / "trials.csv", rows)
    summaries = []
    for case, _, _ in cases:
        for model in ("original", "xy_sac"):
            group = [r for r in rows if r["model"] == model and r["case"] == case]
            errors = [r["close_mm"] for r in group if r["close_mm"] is not None]
            summary = dict(case=case, model=model, trials=len(group), closed=len(errors),
                           successes=sum(r["success"] for r in group),
                           mean_mm=round(float(np.mean(errors)), 4) if errors else None,
                           p95_mm=round(float(np.percentile(errors, 95)), 4) if errors else None,
                           final_mm=round(float(np.mean([r["final_mm"] for r in group])), 4),
                           ik_rejects=sum(r["ik_rejects"] for r in group))
            summaries.append(summary)
            print(summary)
    write_csv(out / "summary.csv", summaries)


if __name__ == "__main__":
    main()

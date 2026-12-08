"""#7 학습된 정책을 관측 노이즈 수준별로 평가.

사용: PYTHONPATH=. python3 records/noise_eval.py <run_dir> [n_seeds=30]
seed 100..(100+n-1) + 경계 8개, 결정적 행동. 수준별 한 줄 출력.
"""
import collections, copy, math, sys
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from learning.evaluate import EDGE_CASE_PLACEMENTS

LEVELS = {  # 이름: (bias mm, jitter mm, yaw deg)
    "L0": (0, 0, 0), "L1": (1, 0.5, 1), "L2": (2, 1, 2), "L3": (3, 2, 4), "L4": (5, 3, 6),
}
run = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(LEVELS)
base = load_config(run / "config_resolved.yaml")
variant = "smooth" if "smooth" in run.name else "baseline"
model = SAC.load(run / "policy_final.zip", device="cpu")
for name in only:
    b, j, y = LEVELS[name]
    cfg = copy.deepcopy(base)
    cfg["training"]["observation_noise"] = {"cube_xy_bias_std_m": b / 1000, "cube_xy_std_m": j / 1000,
                                            "cube_yaw_std_rad": math.radians(y)}
    env = PickPlaceEnv(config=cfg, variant=variant)
    out = []
    jobs = [(100 + s, None) for s in range(N)] + [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]
    for seed, placement in jobs:
        obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = env.step(a); done = te or tr
        out.append((info["success"], info["elapsed_s"], f"{info['termination_reason']}@{info['stage']}", info["mean_action_change"]))
    env.close()
    ok = [o for o in out if o[0]]
    fails = collections.Counter(o[2] for o in out if not o[0])
    t = np.mean([o[1] for o in ok]) if ok else float("nan")
    print(f"{run.name:28s} {name} bias{b} jit{j} yaw{y}: success {sum(o[0] for o in out[:N])}/{N} edge {sum(o[0] for o in out[N:])}/8 "
          f"| t_succ {t:.1f}s | act_chg {np.mean([o[3] for o in out]):.3f} | fail {dict(fails)}", flush=True)

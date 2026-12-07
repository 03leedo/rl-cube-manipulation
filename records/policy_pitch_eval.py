"""학습 정책을 pitch 규칙 IK 모드에서 평가 (#16). 사용: PYTHONPATH=. python3 records/policy_pitch_eval.py <run> [var|rule]"""
import collections, copy, math, sys
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from learning.evaluate import EDGE_CASE_PLACEMENTS
run = Path(sys.argv[1]); mode = sys.argv[2]
cfg = copy.deepcopy(load_config(run / "config_resolved.yaml"))
if mode == "rule":
    cfg["model"]["ik"]["joint_pitch_schedule"] = {
        "radius_m": [0.28, 0.39], "joint_pitch_rad": [math.pi / 2, math.pi / 2 - math.radians(31)],
        "height_slope_rad_per_m": math.radians(0.1) * 1000, "reference_height_m": 0.016}
env = PickPlaceEnv(config=cfg, variant="smooth" if "smooth" in run.name else "baseline")
model = SAC.load(run / "policy_final.zip", device="cpu")
out = []
for seed, pl in [(100 + s, None) for s in range(30)] + [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]:
    obs, info = env.reset(seed=seed, options={"placement": pl} if pl else None); done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True); obs, _, te, tr, info = env.step(a); done = te or tr
    out.append((info["success"], info["elapsed_s"], f"{info['termination_reason']}@{info['stage']}"))
ok = [o for o in out if o[0]]
print(f"{run.name:26s} {mode:4s}: {sum(o[0] for o in out[:30])}/30 edge {sum(o[0] for o in out[30:])}/8 "
      f"t_succ {np.mean([o[1] for o in ok]):.2f}s fail {dict(collections.Counter(o[2] for o in out if not o[0]))}", flush=True)

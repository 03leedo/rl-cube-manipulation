"""#7 학습 정책(policy_best)을 마찰 배율 k로 평가. 모든 geom의 미끄럼 마찰(friction[0])에 k를 곱한다.

사용 (저장소 루트에서): PYTHONPATH=. python3 records/friction_eval.py runs/<run> <k>
"""
import sys, math, collections, numpy as np
from pathlib import Path
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from learning.evaluate import EDGE_CASE_PLACEMENTS
run, k = Path(sys.argv[1]), float(sys.argv[2])
cfg = load_config(run / "config_resolved.yaml")
env = PickPlaceEnv(config=cfg, variant="smooth" if "smooth" in run.name else "baseline")
env.model.geom_friction[:, 0] *= k
model = SAC.load(run / "policy_best.zip", device="cpu")
res, slips = [], []
for seed, pl in [(100 + s, None) for s in range(30)] + [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]:
    obs, info = env.reset(seed=seed, options={"placement": pl} if pl else None)
    rel, done = [], False
    while not done:
        obs, _, te, tr, info = env.step(model.predict(obs, deterministic=True)[0]); done = te or tr
        if info["stage"] == "TRANSPORT":
            rel.append(math.dist(info["cube_position_m"], info["eef_position_m"]))
    res.append((info["success"], f"{info['termination_reason']}@{info['stage']}"))
    if rel: slips.append((max(rel) - min(rel)) * 1000)
fails = collections.Counter(r for ok, r in res if not ok)
print(f"{run.name:22s} 마찰x{k:.1f}: 성공 {sum(ok for ok,_ in res[:30])}/30, 경계 {sum(ok for ok,_ in res[30:])}/8 | 운반 중 큐브-그리퍼 거리 변화 중앙 {np.median(slips):.1f} 최대 {max(slips):.1f} mm | 실패 {dict(fails) or '-'}", flush=True)

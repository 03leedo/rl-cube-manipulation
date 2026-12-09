"""#37 운반 떨림 진단: 정책 행동에 1차 저역통과를 걸고 성공·떨림·가속도를 잰다.

제어기 필터(control.transport_action_smoothing)가 생기기 전 시험용. 이 스크립트의 alpha는 전 단계에 건다.
alpha=0으로 두면 run 설정의 제어기 필터만 적용된다.

a_applied = alpha * a_prev_applied + (1 - alpha) * pi(obs)   (alpha=0이면 원래 정책)
사용 (저장소 루트에서): PYTHONPATH=. python3 records/transport_filter_eval.py runs/<run> <alpha> <friction_k>
"""
import sys, math, collections, json
import numpy as np
from pathlib import Path
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from learning.evaluate import EDGE_CASE_PLACEMENTS

run, alpha, k = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
cfg = load_config(run / "config_resolved.yaml")
env = PickPlaceEnv(config=cfg, variant="smooth" if "smooth" in run.name else "baseline")
env.model.geom_friction[:, 0] *= k
model = SAC.load(run / "policy_best.zip", device="cpu")
dt = float(cfg["control"]["policy_period_s"])

rows = []
for seed, pl in [(100 + s, None) for s in range(30)] + [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]:
    obs, info = env.reset(seed=seed, options={"placement": pl} if pl else None)
    done = False
    tr_act, tr_eef, tr_rel = [], [], []
    while not done:
        raw = np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float64)
        prev = np.asarray(env.controller.previous_action_xy, dtype=np.float64)
        act = alpha * prev + (1.0 - alpha) * raw
        obs, _, te, tr, info = env.step(act)
        done = te or tr
        if info["stage"] == "TRANSPORT" and info.get("policy_active", True):
            tr_act.append((info["action_xy"], info["previous_action_xy"]))
            tr_eef.append(info["eef_position_m"][:2])
            tr_rel.append(math.dist(info["cube_position_m"], info["eef_position_m"]))
    rev = sum(1 for a, p in tr_act if any(a[i] * p[i] < 0 and abs(a[i] - p[i]) > 0.4 for i in (0, 1)))
    e = np.asarray(tr_eef)
    acc = np.linalg.norm(np.diff(e, n=2, axis=0), axis=1) / dt**2 if len(e) > 2 else np.zeros(1)
    rows.append(dict(seed=seed, ok=bool(info["success"]), reason=f"{info['termination_reason']}@{info['stage']}",
                     t=float(info.get("elapsed_s", 0.0)), n=len(tr_act), rev=rev / max(len(tr_act), 1),
                     dchg=float(np.mean([np.linalg.norm(np.subtract(a, p)) for a, p in tr_act])) if tr_act else 0.0,
                     acc_max=float(acc.max()), slip=(max(tr_rel) - min(tr_rel)) * 1000 if tr_rel else 0.0))

dev, edge = rows[:30], rows[30:]
fails = collections.Counter(r["reason"] for r in rows if not r["ok"])
summ = dict(run=run.name, alpha=alpha, k=k, dev=sum(r["ok"] for r in dev), edge=sum(r["ok"] for r in edge),
            rev_mean=float(np.mean([r["rev"] for r in rows])), rev_max=float(max(r["rev"] for r in rows)),
            dchg=float(np.mean([r["dchg"] for r in rows])), acc_max_med=float(np.median([r["acc_max"] for r in rows])),
            acc_max=float(max(r["acc_max"] for r in rows)), transport_ticks=float(np.mean([r["n"] for r in rows])),
            time_s=float(np.mean([r["t"] for r in dev if r["ok"]] or [0])), slip_max=float(max(r["slip"] for r in rows)),
            fails=dict(fails))
print(json.dumps(summ, ensure_ascii=False), flush=True)

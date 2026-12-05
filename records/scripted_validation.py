"""스크립트 검증 (#5): 목표 방향 최대 이동 행동으로 20 seed + 경계 8개.

실행: PYTHONPATH=. python3 records/scripted_validation.py records/scripted_validation.json
"""
import json, sys, time, itertools, numpy as np
from learning.env import PickPlaceEnv
env = PickPlaceEnv()
scale = env.config["observation"]["error_scale_m"] / env.config["control"]["action_scale_xy_m"]
def run(**reset_kw):
    obs, info = env.reset(**reset_kw)
    t0 = time.perf_counter()
    while True:
        obs, r, te, tr, info = env.step(np.clip(obs[8:10] * scale, -1, 1).astype(np.float32))
        if te or tr: break
    wall = time.perf_counter() - t0
    c = info["cube_position_m"]
    return {"success": bool(info["success"]), "reason": info["termination_reason"], "elapsed_s": round(info["elapsed_s"], 2),
            "initial": [round(info["initial_x_m"], 4), round(info["initial_y_m"], 4), round(float(np.degrees(info["initial_yaw_rad"])), 1)],
            "final_cube_xy_m": [round(c[0], 4), round(c[1], 4)], "final_yaw_deg": round(float(np.degrees(info["cube_yaw_rad"])), 1),
            "ik_reject_count": info["ik_reject_count"], "ticks": info["ticks"], "ticks_per_s": round(info["ticks"] / wall, 1)}
rows = []
for seed in range(20):
    rows.append({"case": f"seed {seed}", **run(seed=seed)})
for x, y, yaw in itertools.product((0.270, 0.330), (-0.060, 0.060), (0.0, 45.0)):
    rows.append({"case": f"edge x={x} y={y} yaw={yaw}", **run(seed=0, options={"placement": {"x_m": x, "y_m": y, "yaw_rad": np.radians(yaw)}})})
for r in rows:
    print(f"{r['case']:30s} {r['reason']:22s} t={r['elapsed_s']:5.2f} cube={r['final_cube_xy_m']} yaw={r['final_yaw_deg']:6.1f} rej={r['ik_reject_count']} {r['ticks_per_s']} ticks/s")
seeds = rows[:20]; edges = rows[20:]
summary = {"seeds_success": sum(r["success"] for r in seeds), "seeds_total": 20,
           "edges_success": sum(r["success"] for r in edges), "edges_total": 8,
           "mean_ticks_per_s": round(float(np.mean([r["ticks_per_s"] for r in rows])), 1),
           "final_x_err_mm_mean": round(float(np.mean([r["final_cube_xy_m"][0] - 0.39 for r in rows if r["success"]]) * 1000), 1),
           "final_x_err_mm_max": round(float(np.max([abs(r["final_cube_xy_m"][0] - 0.39) for r in rows if r["success"]]) * 1000), 1)}
print(json.dumps(summary))
if len(sys.argv) > 1:
    json.dump({"summary": summary, "cases": rows}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)

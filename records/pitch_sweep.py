"""#16 고정 pitch 스윕: 기울기별 도달성 + oracle 집기·운반·놓기.

사용: python pitch_sweep.py <tilt_deg> [seeds]   (tilt 'var' = 기존 가변 방식)
출력: 한 줄 요약 (도달 실패 지점, 성공 수, 실패 사유, 최종 큐브 위치 오차)
"""
import copy, sys, collections
import numpy as np
from learning.env import PickPlaceEnv, load_config
from learning.evaluate import EDGE_CASE_PLACEMENTS

tilt = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
cfg = load_config("config.yaml")
cfg = copy.deepcopy(cfg)
if tilt.startswith("s:"):   # s:r0,t0,r1,t1,...  (반경 m, 기울기 deg)
    v = [float(x) for x in tilt[2:].split(",")]
    cfg["model"]["ik"]["joint_pitch_schedule"] = {"radius_m": v[0::2],
                                                  "joint_pitch_rad": [float(np.pi / 2 - np.radians(t)) for t in v[1::2]]}
    if len(sys.argv) > 4:     # 높이 기울기 (deg/mm), 기준 높이 0.016
        cfg["model"]["ik"]["joint_pitch_schedule"].update(height_slope_rad_per_m=float(np.radians(float(sys.argv[4])) * 1000),
                                                          reference_height_m=0.016)
    if len(sys.argv) > 3 and sys.argv[3] != "-":     # 놓기 보정 x override
        cfg["control"]["place_offset_xy_m"] = [float(sys.argv[3]), 0.0]
elif tilt != "var":
    cfg["model"]["ik"]["fixed_joint_pitch_rad"] = float(np.pi / 2 - np.radians(float(tilt)))
env = PickPlaceEnv(config=cfg)
env.reset(seed=0)
c = cfg["control"]; t = cfg["task"]
# 도달성 (gripperframe 기준이 아니라 잡는 중심 기준이 정확하지만, 여기선 gripperframe 목표로 근사)
miss = []
for x in (0.27, 0.30, 0.33):
    for y in (-0.06, 0.0, 0.06):
        for z in (c["approach_height_m"], c["grasp_height_m"]):
            if not env.robot.solve_ik(np.array([x, y, z]), 0.0).ok:
                miss.append(f"({x:.2f},{y:+.2f},{z:.3f})")
gx, gy = t["goal_center_xy_m"]
for dx in (-0.011, 0.0):
    for z in (c["transport_height_m"], c["place_height_m"]):
        if not env.robot.solve_ik(np.array([gx + dx, gy, z]), 0.0).ok:
            miss.append(f"goal({gx+dx:.3f},{z:.3f})")

scale = float(cfg["observation"]["error_scale_m"]); step = float(c["action_scale_xy_m"])


def run(seed, placement=None):
    obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(np.clip(obs[8:10] * scale / step, -1, 1))
        done = term or trunc
    err = np.array(info["cube_position_m"][:2]) - np.array([gx, gy])
    return info["success"], info["termination_reason"], info["stage"], err, info["ik_reject_count"]


res = [run(s) for s in range(N)] + [run(i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]
ok = sum(r[0] for r in res[:N]); ok_e = sum(r[0] for r in res[N:])
reasons = collections.Counter(f"{r[1]}@{r[2]}" for r in res if not r[0])
errs = np.array([r[3] for r in res if r[0]]) * 1000
iks = sum(r[4] for r in res)
e = f"place err mean ({errs[:,0].mean():+.1f},{errs[:,1].mean():+.1f}) max|.| {np.abs(errs).max():.1f} mm" if len(errs) else "-"
print(f"tilt={tilt:>4} zs={sys.argv[4] if len(sys.argv)>4 else 0} off={cfg['control']['place_offset_xy_m'][0]} reach_miss={len(miss)} {' '.join(miss[:6])} | seeds {ok}/{N} edge {ok_e}/8 | ik_rejects {iks} | {e} | fail {dict(reasons)} | edge_fail {[i for i,r in enumerate(res[N:]) if not r[0]]}", flush=True)

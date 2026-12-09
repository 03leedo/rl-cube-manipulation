"""#39 저마찰 ALIGN_DESCEND 시간 초과 추적: 어떤 진입 조건(XY, 높이, yaw, 그리퍼)이 막히는지.
사용 (저장소 루트에서): PYTHONPATH=. python3 records/descend_trace.py runs/<run> <k> [seed...]
"""
import sys, math, collections
import numpy as np
from pathlib import Path
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config

run, k = Path(sys.argv[1]), float(sys.argv[2])
seeds = [int(s) for s in sys.argv[3:]] or list(range(100, 130))
cfg = load_config(run / "config_resolved.yaml")
env = PickPlaceEnv(config=cfg, variant="smooth" if "smooth" in run.name else "baseline")
env.model.geom_friction[:, 0] *= k
model = SAC.load(run / "policy_best.zip", device="cpu")
env.reset(seed=0); c = env.controller.config
open_rad = env.gripper_open_rad
rows = []


def on_tick(r):
    if r["stage"] != "ALIGN_DESCEND":
        return
    e, q = np.asarray(r["eef_position_m"]), np.asarray(r["cube_position_m"])
    yaw_err = math.remainder(float(r["cube_yaw_rad"]) - env.robot.jaw_yaw(), math.pi / 2)
    rows.append(dict(t=r["elapsed_s"], dxy=1000 * math.dist(e[:2], q[:2]), z=1000 * e[2],
                     yaw=math.degrees(yaw_err), grip=env.robot.gripper_angle(), cube=1000 * q[:2]))


env.add_tick_callback(on_tick)
blocked = collections.Counter()
for seed in seeds:
    rows.clear()
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, te, tr, info = env.step(model.predict(obs, deterministic=True)[0])
        done = te or tr
    if info["success"] or "ALIGN_DESCEND" not in info["termination_reason"]:
        print(f"seed {seed}: {'ok' if info['success'] else info['termination_reason']}")
        continue
    first, last = rows[0], rows[-1]
    tail = rows[-40:]
    ok_xy = [r["dxy"] <= c.xy_tolerance_m * 1000 for r in tail]
    ok_z = [abs(r["z"] - c.grasp_height_m * 1000) <= c.z_tolerance_m * 1000 for r in tail]
    ok_yaw = [abs(math.radians(r["yaw"])) <= c.yaw_tolerance_rad for r in tail]
    ok_open = [r["grip"] >= open_rad - env.open_margin for r in tail]
    print(f"seed {seed}: TIMEOUT  cube moved {math.dist(first['cube'], last['cube']):.1f} mm | last 2 s ok-rate "
          f"xy {np.mean(ok_xy):.0%} z {np.mean(ok_z):.0%} yaw {np.mean(ok_yaw):.0%} open {np.mean(ok_open):.0%} | "
          f"last dxy {last['dxy']:.1f} mm z {last['z']:.1f} yaw {last['yaw']:.1f} deg grip {last['grip']:.2f}")
    for name, ok in (("xy", ok_xy), ("z", ok_z), ("yaw", ok_yaw), ("open", ok_open)):
        if np.mean(ok) < 0.5:
            blocked[name] += 1
print("blocked by:", dict(blocked))

"""시뮬 그리퍼 쥐는 힘 실험 (#68).

닫힘 명령(control.gripper_closed_rad)·그리퍼 최대 토크(actuator forcerange)·마찰 배율 조합마다
정답 방향 스크립트 정책으로 회차를 돌리고 다음을 잰다.
  - 성공, 실패 이유(grasp_lost 등)
  - 들기~내리기 동안 그리퍼 좌표계에서 큐브가 움직인 거리(미끄러짐)
  - 닫은 뒤 그리퍼 각도(조임 정도)
  - 운반 끝에 hold_s 동안 멈춰 있을 때의 추가 미끄러짐(ROS 경로처럼 오래 들고 있는 경우)
실행: PYTHONPATH=. python3 records/grip_force_sim.py --jobs 12
"""
import argparse
import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def run(args):
    closed, force, friction, seed, hold_s, phys = args
    import mujoco
    from learning.env import PickPlaceEnv, load_config
    from robot.control import Phase

    cfg = copy.deepcopy(load_config("config.yaml"))
    cfg["control"]["gripper_closed_rad"] = closed
    cfg.setdefault("training", {})["friction_scale_range"] = [friction, friction]
    env = PickPlaceEnv(config=cfg)
    grip_act = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"))
    env.model.actuator_forcerange[grip_act] = [-force, force]
    apply_physics(env, phys)
    scale = float(cfg["observation"]["error_scale_m"])
    step = float(cfg["control"]["action_scale_xy_m"])
    obs, _ = env.reset(seed=seed)

    def rel():
        pose = env._cube_pose()
        axes = env.robot._grip_axes_base()
        return axes.T @ (pose.center - env.robot.grip_position())

    marks = {}
    depth = [0.0]

    def penetration():
        worst = 0.0
        for c in env.data.contact[: env.data.ncon]:
            if env.cube_geom in (c.geom1, c.geom2):
                worst = min(worst, float(c.dist))
        return -worst * 1000
    held_angle = []
    original = env._tick
    paused = [False]

    def tick(action):
        phase = env.controller.phase
        if phase == Phase.LIFT and "lift" not in marks:
            marks["lift"] = rel()
        if phase in (Phase.LIFT, Phase.TRANSPORT):
            held_angle.append(env.robot.gripper_angle())
            depth[0] = max(depth[0], penetration())
        if phase == Phase.LOWER_RELEASE and "lower" not in marks:
            marks["lower"] = rel()
            if hold_s > 0 and not paused[0]:
                # 운반을 마친 자세로 hold_s 동안 멈춰 있는다(ROS 경로에서 운반이 2~3배 길었던 것 흉내).
                paused[0] = True
                for _ in range(int(hold_s / env.model.opt.timestep)):
                    env._mj.mj_step(env.model, env.data)
                    depth[0] = max(depth[0], penetration())
                env._mj.mj_forward(env.model, env.data)
                marks["after_hold"] = rel()
        return original(action)

    env._tick = tick
    done = False
    info = {}
    while not done:
        action = np.clip(obs[8:10] * scale / step, -1, 1)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    env.close()
    slip = float(np.linalg.norm(marks["lower"] - marks["lift"]) * 1000) if "lower" in marks and "lift" in marks else None
    hold_slip = (float(np.linalg.norm(marks["after_hold"] - marks["lower"]) * 1000)
                 if "after_hold" in marks else None)
    return dict(closed=closed, force=force, friction=friction, seed=seed, hold_s=hold_s,
                success=bool(info.get("success")), reason=info.get("reason") or info.get("termination_reason"),
                slip_mm=slip, hold_slip_mm=hold_slip, depth_mm=depth[0], phys=phys,
                held_angle=float(np.median(held_angle)) if held_angle else None)


def apply_physics(env, phys):
    """큐브 접촉 설정을 바꾼다. priority를 올려 큐브-jaw 접촉에 큐브 값이 쓰이게 한다."""
    m = env.model
    g = env.cube_geom
    if phys.get("solref"):
        m.geom_priority[g] = 1
        m.geom_solref[g] = phys["solref"]
        m.geom_solmix[g] = 1.0
    if phys.get("solimp"):
        m.geom_priority[g] = 1
        m.geom_solimp[g] = phys["solimp"]
    if phys.get("elliptic"):
        m.opt.cone = 1
    if phys.get("impratio"):
        m.opt.impratio = phys["impratio"]
    if phys.get("noslip"):
        m.opt.noslip_iterations = phys["noslip"]


PRESETS = {
    "base": {},
    "stiff": {"solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0]},
    "stiff_ell": {"solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0], "elliptic": True, "impratio": 10},
    "ell": {"elliptic": True, "impratio": 10},
    "stiff_ell_ns": {"solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0], "elliptic": True,
                     "impratio": 10, "noslip": 3},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--closed", type=float, nargs="+", default=[0.0, -0.1, -0.2, -0.3])
    parser.add_argument("--force", type=float, nargs="+", default=[3.35, 1.0, 0.5])
    parser.add_argument("--friction", type=float, nargs="+", default=[1.0, 0.6, 0.45])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--hold-s", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--out", default="runs/grip_force.jsonl")
    parser.add_argument("--physics", nargs="+", default=["base"], choices=sorted(PRESETS))
    args = parser.parse_args()
    jobs = [(c, f, fr, s, args.hold_s, dict(PRESETS[p], name=p))
            for p, c, f, fr, s in itertools.product(args.physics, args.closed, args.force, args.friction, range(args.seeds))]
    with ProcessPoolExecutor(args.jobs) as pool, open(args.out, "w") as f:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
    print("physics closed force fric | success | 이유 | 미끄러짐 중앙/최대 mm | 정지 2초 추가 중앙/최대 mm | 조임 각도")
    for p, *key in itertools.product(args.physics, args.closed, args.force, args.friction):
        key = tuple(key)
        g = [r for r in rows if r["phys"]["name"] == p and (r["closed"], r["force"], r["friction"]) == key]
        reasons = {}
        for r in g:
            if not r["success"]:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        s = [r["slip_mm"] for r in g if r["slip_mm"] is not None]
        h = [r["hold_slip_mm"] for r in g if r["hold_slip_mm"] is not None]
        a = [r["held_angle"] for r in g if r["held_angle"] is not None]
        fmt = lambda v: f"{np.median(v):5.1f}/{np.max(v):5.1f}" if v else "  -  "
        d = [r["depth_mm"] for r in g]
        print(f"{p:12s} {key[0]:5.2f} {key[1]:4.2f} {key[2]:4.2f} | {sum(r['success'] for r in g):2d}/{len(g)} | "
              f"{reasons or ''} | {fmt(s)} | {fmt(h)} | {np.median(a) if a else float('nan'):.3f} | 파고듦 최대 {np.max(d):.1f} mm")


if __name__ == "__main__":
    main()

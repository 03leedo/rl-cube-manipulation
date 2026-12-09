"""시뮬 ↔ 실물 어댑터 그림자 실행 (통합 검사).

시뮬 회차를 정책으로 돌리면서 매 틱
  - 시뮬 측정 → env._controller_state (시뮬 경로)
  - 같은 관절값·큐브 참값 → week06 FK + robot.adapter.Arm.state (실물 경로)
를 만들고, 두 개의 그림자 PhaseController(시뮬 상태 / 실물 상태)에 같은 dt로 넣는다.
실물 쪽 행동은 robot.adapter.load_policy의 predict로 따로 구한다.
단계·명령·행동이 처음 어긋나는 틱과 불리언 판정 불일치를 기록한다.

사용: PYTHONPATH=. python3 records/shadow_real.py <run_dir> <n_seeds> <grasp_xy_tol_m>
"""
import collections, copy, math, sys
from pathlib import Path
import numpy as np
from learning.env import PickPlaceEnv, load_config
from robot.adapter import Arm, load_policy
from robot.control import PhaseController
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from stable_baselines3 import SAC

run = Path(sys.argv[1]); N = int(sys.argv[2]); tol = float(sys.argv[3])
cfg = load_config(run / "config_resolved.yaml")
real_cfg = copy.deepcopy(cfg)
real_cfg["real"].update(
    gripper_frame_to_grasp_center=[-cfg["model"]["grasp_center_offset_m"][2], cfg["model"]["grasp_center_offset_m"][1],
                                   cfg["model"]["grasp_center_offset_m"][0]],   # 시뮬 offset [x,y,z] → 실물 frame [-z,y,x]
    wrist_yaw_mapping=[-1.0, 0.0, 0.0],                     # 시뮬 jaw 닫힘축 (+Z) → 실물 frame
    tool_pitch_rad=1.0, surface_z_m=float(cfg["model"]["surface_z_m"]),
    joint_tolerance_rad=0.05, grasp_gripper_range_rad=[0.03, 0.45],
    grasp_xy_tolerance_m=tol, ready_joint_positions_rad=list(cfg["model"]["initial_qpos"]))
arm = Arm(real_cfg); arm.configure_policy()
# 시뮬은 잡힌 각도(+0.002)가 빈 닫힘(0.0)과 같아 설정 검사를 통과하는 범위를 만들 수 없다.
# 검사 전용으로 잡힌 각도 근처 범위를 직접 넣는다 (CLOSE 중 jaw 접촉 틱의 0.07 포함).
arm.grasp_range = np.array([float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0.0,0.08').split(',')])
predict_real = load_policy(run / "policy_final.zip", run / "config_resolved.yaml", real_cfg)
model = SAC.load(run / "policy_final.zip", device="cpu")
variant = "smooth" if "smooth" in run.name else "baseline"
env = PickPlaceEnv(config=cfg, variant=variant)
half = cfg["task"]["cube_size_m"] / 2
BOOLS = ("gripper_open", "grasped", "lifted", "released", "supported", "bottom_inside")

mismatch = collections.Counter(); first_div = []; succ = 0; held_angles = []
max_eef = collections.defaultdict(float); max_yaw = 0.0; max_act = 0.0
for seed in range(100, 100 + N):
    obs, info = env.reset(seed=seed)
    sh_sim, sh_real = PhaseController(cfg), PhaseController(real_cfg)
    ctx = {"div": None, "tick": 0}
    orig_tick = env._tick

    def tick(action, orig_tick=orig_tick):
        global max_eef, max_yaw, max_act
        m = env._measured
        s_sim = env._controller_state(m)
        q = env.robot.qpos()
        pose = m["pose"]
        bottom = float(cfg["model"]["surface_z_m"]) + env._tracker.bottom_height(pose)
        cube = dict(x_m=float(pose.center[0]), y_m=float(pose.center[1]), yaw_rad=float(pose.yaw), bottom_z_m=bottom)
        s_real = arm.state(forward_matrix(q[:5])[:3, 3], q, cube)
        if m["grasped"]:
            held_angles.append(q[5])
        ph = sh_sim.phase.name
        max_eef[ph] = max(max_eef[ph], float(np.linalg.norm(np.subtract(s_sim.eef_position_m, s_real.eef_position_m))))
        max_yaw = max(max_yaw, abs(math.remainder(s_sim.gripper_yaw_rad - s_real.gripper_yaw_rad, math.pi / 2)))
        for b in BOOLS:
            if getattr(s_sim, b) != getattr(s_real, b):
                mismatch[(sh_sim.phase.name, b)] += 1
        a_real = action
        if sh_real.policy_active and not sh_real.done:
            a_real = predict_real(sh_real, s_real)
            if sh_sim.policy_active and ctx["div"] is None:
                max_act = max(max_act, float(np.max(np.abs(np.subtract(a_real, action)))))
        dt = float(env.data.time) - env._last_update_time
        c_sim, p_sim = sh_sim.update(s_sim, tuple(action), dt)
        c_real, p_real = sh_real.update(s_real, tuple(a_real), dt)
        if ctx["div"] is None and (p_sim != p_real or c_sim.done != c_real.done or c_sim.gripper_open != c_real.gripper_open
                                   or np.linalg.norm(np.subtract(c_sim.target_position_m, c_real.target_position_m)) > 1e-3):
            dist = math.dist(s_real.eef_position_m[:2], (cube["x_m"], cube["y_m"]))
            ctx["div"] = (ctx["tick"], p_sim.name, p_real.name,
                          f"{c_real.reason or '-'} q5={q[5]:+.3f} dist={dist*1000:.1f}mm jaws={int(m['contacts'].fixed_jaw)}{int(m['contacts'].moving_jaw)}")
        ctx["tick"] += 1
        return orig_tick(action)

    env._tick = tick
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, te, tr, info = env.step(a); done = te or tr
    env._tick = orig_tick
    assert sh_sim.phase == env.controller.phase or sh_sim.done, (sh_sim.phase, env.controller.phase)
    succ += info["success"]
    if ctx["div"]:
        first_div.append((seed, *ctx["div"], info["termination_reason"]))
print(f"run {run.name} grasp_xy_tol {tol*1000:.0f} mm: sim success {succ}/{N}, episodes where real path diverges: {len(first_div)}/{N}")
print(f"  max |eef_sim - eef_real| by phase (mm): { {k: round(v*1000, 2) for k, v in max_eef.items()} }")
print(f"  band {arm.grasp_range.tolist()}, max gripper yaw diff (mod 90°) {math.degrees(max_yaw):.3f}°, "
      f"max policy action diff {max_act:.2e}")
print(f"  sim held gripper angle: min {min(held_angles):.3f} max {max(held_angles):.3f} rad")
print(f"  boolean mismatches (phase, field): {dict(mismatch)}")
for d in first_div[:8]:
    print(f"  seed {d[0]}: diverge at tick {d[1]} sim={d[2]} real={d[3]} real_reason={d[4]} (sim outcome {d[5]})")

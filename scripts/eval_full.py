"""full 정책 평가: 성공 수, 종료 이유, 닫을 때 손목-큐브 어긋난 각, 성공 시 놓는 높이. 사용: python scripts/eval_full.py 설정.yaml 정책.zip 시작seed 회수"""
import sys, collections, numpy as np
sys.path.insert(0, ".")
from learning.env import PickPlaceEnv, load_config
from robot.control import Phase
from stable_baselines3 import SAC
cfg = load_config(sys.argv[1]); env = PickPlaceEnv(config=cfg); model = SAC.load(sys.argv[2], device="cpu")
s0, n = int(sys.argv[3]), int(sys.argv[4]); out = collections.Counter(); drops = []; mis = []
for seed in range(s0, s0 + n):
    obs, _ = env.reset(seed=seed); done = False; prev = None; h = None
    while not done:
        z = 1000 * env._tracker.bottom_height(env._measured["pose"]) if env._measured else 0.0
        a, _ = model.predict(obs, deterministic=True); obs, r, t, tr, info = env.step(a); done = t or tr
        ph = env.controller.phase
        if ph == Phase.CLOSE and prev == Phase.APPROACH:
            mis.append(abs(np.degrees(np.remainder(env._cube_pose().yaw - env._measured["jaw_yaw"] + np.pi/4, np.pi/2) - np.pi/4)))
        if h is None and ph == Phase.LOWER_RELEASE and prev in (Phase.LIFT, Phase.TRANSPORT): h = z
        prev = ph
    out["success" if info["success"] else info["termination_reason"]] += 1
    if info["success"] and h is not None: drops.append(h)
d = np.array(drops)
print(sys.argv[2], f"{out['success']}/{n}", dict(out.most_common()),
      f"닫기각 중앙 {np.median(mis):.0f}도 20도초과 {np.mean(np.array(mis)>20):.0%}", f"성공 시 놓는 높이 mm 중앙 {np.median(d):.1f}, 5mm 넘는 비율 {np.mean(d > 5):.0%}" if len(d) else "")

"""#27 그리퍼 가림 흉내: 큐브 관측을 가려지기 직전 값으로 고정했을 때의 영향.

잡는 중심이 큐브 관측에서 수평 R 이내, 높이 H 이하로 들어오면 그 순간의 관측(XY·yaw)을 고정하고
CLOSE부터 풀어 준다. 시뮬에서 큐브 관측을 쓰는 곳은 APPROACH(정책 관측·단계 전환)와
ALIGN_DESCEND(하강 목표·정렬 확인·잡을 위치·운반 손목 회전량)뿐이다. env.py·control.py는 그대로다.

사용 (저장소 루트에서):
  PYTHONPATH=. python3 records/occlusion_latch.py run <scripted|run_dir> <H_mm|none> <out.jsonl>
      scripted: seed 0~19 + 경계 8개 / run_dir: policy_best로 seed 100~129 + 경계 8개
  PYTHONPATH=. python3 records/occlusion_latch.py summary <out.jsonl> ...
"""
import json, math, statistics, sys
from collections import Counter
from pathlib import Path
import numpy as np
from learning.env import PickPlaceEnv, load_config, wrap_angle
from learning.evaluate import EDGE_CASE_PLACEMENTS
from robot.control import Phase

LATCH_RADIUS_M = 0.015


class LatchEnv(PickPlaceEnv):
    """가림 구간 동안 큐브 관측을 직전 값으로 고정한다. 성공 판정·물리는 참값 그대로."""

    def __init__(self, *args, latch_height_m=None, **kwargs):
        self.latch_height_m = latch_height_m
        self._clear()
        super().__init__(*args, **kwargs)

    def _clear(self):
        self._latched = None          # (xyz, yaw) 고정한 관측
        self._latch = None            # 고정한 순간의 (시각, 참 xyz, 참 yaw)
        self._prev_true = None        # 직전 측정의 (시각, 참 xyz, 참 yaw)
        self._prev_seen = None        # 직전 측정에서 제어기가 본 (xyz, yaw)
        self._descend_start = None    # ALIGN_DESCEND 첫 측정의 참값
        self.event = {"jaw_touch_before_close": False}

    def reset(self, *args, **kwargs):
        self._clear()
        return super().reset(*args, **kwargs)

    def _measure(self):
        m = super()._measure()
        pose, t = m["pose"], float(self.data.time)
        true = (t, pose.center.copy(), float(pose.yaw))
        phase = self.controller.phase            # 이 측정을 받기 전 단계
        if phase <= Phase.ALIGN_DESCEND and m["contacts"].any_jaw:
            self.event["jaw_touch_before_close"] = True
        if phase == Phase.ALIGN_DESCEND and self._descend_start is None:
            self._descend_start = true
        if phase >= Phase.CLOSE:
            if "decision_t" not in self.event and self._prev_true is not None:
                # 직전 측정에서 ALIGN_DESCEND → CLOSE 로 넘어가며 잡을 위치·손목 회전량을 정했다.
                dt_, dxyz, dyaw = self._prev_true
                sxyz, syaw = self._prev_seen
                self.event["decision_t"] = dt_
                # 잡을 위치를 정할 때 쓴 관측과 그 순간 참값의 차이 (고정 없으면 0)
                self.event["decision_err_xy_mm"] = float(np.linalg.norm(sxyz[:2] - dxyz[:2]) * 1000)
                self.event["decision_err_yaw_deg"] = abs(math.degrees(math.remainder(syaw - dyaw, math.pi / 2)))
                if self._descend_start is not None:
                    _, axyz, ayaw = self._descend_start
                    self.event["descend_move_xy_mm"] = float(np.linalg.norm(dxyz[:2] - axyz[:2]) * 1000)
                    self.event["descend_move_yaw_deg"] = abs(math.degrees(wrap_angle(dyaw - ayaw)))
                if self._latch is not None:
                    lt, lxyz, lyaw = self._latch
                    self.event["age_s"] = dt_ - lt
                    self.event["cube_move_xy_mm"] = float(np.linalg.norm(dxyz[:2] - lxyz[:2]) * 1000)
                    self.event["cube_move_yaw_deg"] = abs(math.degrees(wrap_angle(dyaw - lyaw)))
            self._latched = None
        elif self.latch_height_m is not None and phase in (Phase.APPROACH, Phase.ALIGN_DESCEND):
            if self._latched is None:
                seen_xy = np.asarray(m["seen_cube"][0][:2])
                near = np.linalg.norm(m["eef"][:2] - seen_xy) <= LATCH_RADIUS_M
                if near and m["eef"][2] <= self.latch_height_m:
                    self._latched = (m["seen_cube"][0].copy(), float(m["seen_cube"][1]))
                    self._latch = true
                    self.event["latch_t"] = t
                    self.event["latch_phase"] = phase.name
            else:
                m["seen_cube"] = (self._latched[0].copy(), self._latched[1])
        self._prev_true = true
        self._prev_seen = (np.asarray(m["seen_cube"][0]).copy(), float(m["seen_cube"][1]))
        return m


def run(target, height_mm, out_path):
    h = None if height_mm == "none" else float(height_mm) / 1000
    if target == "scripted":
        env = LatchEnv(config_path="config.yaml", latch_height_m=h)
        scale = env.config["observation"]["error_scale_m"] / env.config["control"]["action_scale_xy_m"]
        act = lambda obs: np.clip(obs[8:10] * scale, -1, 1).astype(np.float32)
        seeds = range(0, 20)
    else:
        from stable_baselines3 import SAC
        run_dir = Path(target)
        cfg = load_config(run_dir / "config_resolved.yaml")
        variant = "smooth" if "smooth" in run_dir.name else "baseline"
        env = LatchEnv(config=cfg, variant=variant, latch_height_m=h)
        model = SAC.load(run_dir / "policy_best.zip", device="cpu")
        act = lambda obs: model.predict(obs, deterministic=True)[0]
        seeds = range(100, 130)
    jobs = [(s, None) for s in seeds] + [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)]
    name = target if target == "scripted" else Path(target).name
    with open(out_path, "w") as f:
        for seed, placement in jobs:
            obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
            done = False
            while not done:
                obs, _, te, tr, info = env.step(act(obs)); done = te or tr
            entry = info.get("stage_entry_times_s", {})
            row = {"target": name, "height_mm": height_mm, "seed": seed, "edge": placement is not None,
                   "success": bool(info["success"]), "reason": info["termination_reason"], "stage": info["stage"],
                   "align_descend_s": (entry["CLOSE"] - entry["ALIGN_DESCEND"]
                                       if "CLOSE" in entry and "ALIGN_DESCEND" in entry else None),
                   **env.event}
            f.write(json.dumps(row) + "\n")
    env.close()


def summary(paths):
    rows = [json.loads(l) for p in paths for l in open(p)]
    groups = {}
    for r in rows:
        groups.setdefault((r["target"], r["height_mm"]), []).append(r)
    def q(rs, k, fn):
        vals = [r[k] for r in rs if r.get(k) is not None]
        return f"{fn(vals):.2f}" if vals else "-"
    print("| 대상 | H (mm) | 성공 (일반) | 성공 (경계) | 관측 나이 중앙값·최대 (s) | 잡을 위치 오차 최대 XY (mm)·yaw (°) | 하강 중 큐브 이동 최대 XY (mm) | 하강 중 jaw 접촉 | 실패 |")
    print("|---|---|---:|---:|---|---|---|---:|---|")
    key = lambda k: (k[0], 1e9 if k[1] == "none" else -float(k[1]))
    for (target, h), rs in sorted(groups.items(), key=lambda kv: key(kv[0])):
        normal, edge = [r for r in rs if not r["edge"]], [r for r in rs if r["edge"]]
        fails = Counter(f"{r['reason']}@{r['stage']}" for r in rs if not r["success"])
        print(f"| {target} | {h} | {sum(r['success'] for r in normal)}/{len(normal)} | {sum(r['success'] for r in edge)}/{len(edge)} "
              f"| {q(rs, 'age_s', statistics.median)} · {q(rs, 'age_s', max)} "
              f"| {q(rs, 'decision_err_xy_mm', max)} · {q(rs, 'decision_err_yaw_deg', max)} "
              f"| {q(rs, 'descend_move_xy_mm', max)} | {sum(r['jaw_touch_before_close'] for r in rs)}/{len(rs)} | {dict(fails) or '-'} |")
    ad = [r["align_descend_s"] for r in rows if r["height_mm"] == "none" and r["align_descend_s"] is not None]
    if ad:
        print()
        print(f"ALIGN_DESCEND 체류 시간 (가림 없음): 중앙값 {statistics.median(ad):.2f} s, 최대 {max(ad):.2f} s, 회차 {len(ad)}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    else:
        summary(sys.argv[2:])

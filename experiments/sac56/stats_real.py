"""12/16 실물 로그에서 시뮬에 넣을 실물 특성 추출 (#72 후보).

프로젝트 루트에서: python3 records/real_env_stats.py
"""
import collections, glob, json, math
import numpy as np

runs = sorted(glob.glob("records/policy_real_20261216_*/"))
GOAL = np.array([0.39, 0.0])
wrap4 = lambda a: (a + math.pi / 4) % (math.pi / 2) - math.pi / 4

static = collections.defaultdict(list)   # 정책 시작 전 큐브 정지 구간 관측
ages, procs, rates = [], [], []
occl = collections.defaultdict(list); occl_reason = collections.Counter(); occl_time = collections.Counter()
phase_time = collections.Counter()
lag_best = []; steady = collections.defaultdict(list)
grip = collections.defaultdict(list)
starts, cubes0, places = [], [], []
step_dt, pub_dt = [], []
joint_err = collections.defaultdict(list)

for run in runs:
    ev = [json.loads(l) for l in open(run + "control.jsonl") if l.strip()]
    mon = [e for e in ev if e["event"] == "monitor"]
    steps = [e for e in ev if e["event"] == "step"]
    pubs = [e for e in ev if e["event"] == "published"]
    t0 = steps[0]["monotonic_s"] if steps else None
    phase_at = lambda t: ([s["phase"] for s in steps if s["monotonic_s"] <= t] or ["PRE"])[-1]
    # --- 비전: 정지 큐브 잡음, 지연, 갱신 주기
    pre = [m["samples"]["cube"]["value"] for m in mon if m["samples"].get("cube") and m["samples"]["cube"]["value"].get("valid")
           and (t0 is None or m["monotonic_s"] < t0)]
    if len(pre) >= 5:
        xy = np.array([[c["x_m"], c["y_m"]] for c in pre]); yaw = np.array([c["yaw_rad"] for c in pre])
        static["sx"].append(xy[:, 0].std()); static["sy"].append(xy[:, 1].std())
        static["syaw"].append(np.std(np.unwrap(4 * yaw) / 4))
        cubes0.append((xy[:, 0].mean(), xy[:, 1].mean(), math.degrees(abs(wrap4(float(np.median(yaw)))))))
    for m in mon:
        c = m["samples"].get("cube")
        if c:
            ages.append(c["age_s"]); v = c["value"]
            if "processed_stamp_sec" in v: procs.append(v["processed_stamp_sec"] - v["capture_stamp_sec"])
    seqs = [(m["monotonic_s"], m["samples"]["cube"]["value"]["seq"]) for m in mon if m["samples"].get("cube")]
    for (ta, sa), (tb, sb) in zip(seqs, seqs[1:]):
        if 0 < tb - ta < 2 and sb >= sa: rates.append((sb - sa) / (tb - ta))
    # --- 가림
    last_occ = None
    for e in ev:
        if e["event"] == "occluded":
            occl_reason[(e["phase"], e["reason"])] += 1; last_occ = e
        elif e["event"] == "visible" and last_occ:
            occl[last_occ["phase"]].append(e["occluded_s"]); occl_time[last_occ["phase"]] += e["occluded_s"]; last_occ = None
    for a, b in zip(steps, steps[1:]):
        dt = b["monotonic_s"] - a["monotonic_s"]
        if dt < 1: phase_time[a["phase"]] += dt; step_dt.append(dt)
    for a, b in zip(pubs, pubs[1:]):
        dt = b["monotonic_s"] - a["monotonic_s"]
        if dt < 1: pub_dt.append(dt)
    # --- 추종: 발행 목표와 FK, 지연 추정
    fk = [(m["monotonic_s"], np.array(m["samples"]["fk"]["value"])) for m in mon if m["samples"].get("fk")]
    if t0 is not None and len(fk) > 10 and pubs:
        ft = np.array([t for t, _ in fk]); fx = np.array([x for _, x in fk])
        pt = np.array([p["monotonic_s"] for p in pubs]); px = np.array([p["frame_xyz"] for p in pubs])
        moving = [i for i in range(1, len(ft)) if ft[i] > t0 and np.linalg.norm(fx[i] - fx[i - 1]) > 0.003]
        if len(moving) > 5:
            errs = []
            for lag in np.arange(0.0, 1.01, 0.05):
                e = []
                for i in moving:
                    j = np.searchsorted(pt, ft[i] - lag) - 1
                    if j >= 0: e.append(np.linalg.norm((fx[i] - px[j])[:2]))
                errs.append((np.mean(e), lag))
            lag_best.append(min(errs)[1])
        for t, target, p in zip(pt, px, pubs):
            if t < t0: continue
            j = np.searchsorted(ft, t + 0.6)
            if j < len(ft) and j + 2 < len(ft) and np.linalg.norm(fx[j + 2] - fx[j]) < 0.001:
                steady[phase_at(t)].append(fx[j] - target)
    # --- 그리퍼: 발행 목표 대비 측정
    jt = [(m["monotonic_s"], m["samples"]["joints"]["value"]) for m in mon if m["samples"].get("joints")]
    jtt = np.array([t for t, _ in jt]) if jt else np.array([])
    for p in pubs:
        if t0 is None or p["monotonic_s"] < t0: continue
        j = np.searchsorted(jtt, p["monotonic_s"] + 0.6)
        if j < len(jt): grip[(phase_at(p["monotonic_s"]), round(p["gripper_rad"], 2))].append(jt[j][1][5])
    # --- 관절 목표 대비 (ik_target)
    for e in ev:
        if e["event"] != "ik_target" or t0 is None or e["monotonic_s"] < t0: continue
        j = np.searchsorted(jtt, e["monotonic_s"] + 0.6)
        if j < len(jt):
            d = np.array(jt[j][1][:5]) - np.array(e["positions"][:5])
            joint_err[phase_at(e["monotonic_s"])].append(d)
    for e in ev:
        if e["event"] == "from_current_goal": starts.append(e["frame_xyz"])
    end = [e for e in ev if e["event"] == "finished"][-1]
    if "HOLD" in {s["phase"] for s in steps}:
        last = [m["samples"]["cube"]["value"] for m in mon if m["samples"].get("cube") and m["samples"]["cube"]["value"].get("valid")][-3:]
        places.append(np.mean([[c["x_m"] - GOAL[0], c["y_m"] - GOAL[1], math.degrees(wrap4(c["yaw_rad"]))] for c in last], axis=0))

mm = lambda v: 1000 * np.asarray(v)
print("== 비전")
print(f"정지 큐브 흔들림 std: x {np.median(mm(static['sx'])):.2f} mm, y {np.median(mm(static['sy'])):.2f} mm, yaw {np.degrees(np.median(static['syaw'])):.2f} deg (회차 중앙값, n={len(static['sx'])})")
print(f"관측 나이(촬영→제어 수신 후 모니터): 중앙 {np.median(ages)*1000:.0f} ms, p90 {np.percentile(ages, 90)*1000:.0f} ms; 비전 처리 {np.median(procs)*1000:.0f} ms")
print(f"카메라 갱신 {np.median(rates):.1f} Hz")
print("가림 횟수(단계, 사유):", dict(occl_reason))
for ph, d in occl.items():
    print(f"  가림 {ph:14s} n={len(d):3d} 길이 중앙 {np.median(d):.2f}s p90 {np.percentile(d, 90):.2f}s, 단계 시간 대비 {occl_time[ph] / max(phase_time[ph], 1e-9) * 100:.0f}%")
print("== 제어")
print(f"정책 주기 중앙 {np.median(step_dt)*1000:.0f} ms, 발행 주기 중앙 {np.median(pub_dt)*1000:.0f} ms")
print(f"이동 중 추종 지연 추정(회차별): {lag_best}")
for ph, d in steady.items():
    d = mm(d)
    print(f"  정지 오차 {ph:14s} n={len(d):3d} dx {d[:,0].mean():+5.1f} dy {d[:,1].mean():+5.1f} dz {d[:,2].mean():+5.1f} mm")
for ph, d in joint_err.items():
    d = np.degrees(np.array(d))
    print(f"  관절 오차 {ph:14s} n={len(d):3d} 평균(deg) " + " ".join(f"{v:+5.1f}" for v in d.mean(axis=0)))
print("== 그리퍼 (단계, 명령) → 측정 중앙값")
for k, v in sorted(grip.items()):
    print(f"  {k}: n={len(v)} {np.median(v):.3f}")
print("== 시작·배치·놓기")
print("from_current 시작 잡는 중심:", np.round(starts, 3).tolist())
print("큐브 처음 위치 (x, y, |yaw| deg):", [tuple(np.round(c, 3)) for c in cubes0])
print("HOLD 회차 놓은 위치 - 목표 (dx, dy mm, yaw deg):", [tuple(np.round([p[0]*1000, p[1]*1000, p[2]], 1)) for p in places])

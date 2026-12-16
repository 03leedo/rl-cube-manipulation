"""12/16 실물: 손목 명령(published frame_xyz)과 0.5 s 뒤 실측 FK의 차이를 단계별로 요약 (#70).

이동 중에는 따라가는 지연이 섞이므로 정지 구간(시간 초과 회차의 APPROACH, CLOSE, HOLD)을 본다.
프로젝트 루트에서: python3 records/real_tracking_lag.py [records/policy_real_20261216_*]
"""
import glob
import json
import sys

import numpy as np

runs = sys.argv[1:] or sorted(glob.glob("records/policy_real_20261216_*/"))
for run in runs:
    events = [json.loads(line) for line in open(run.rstrip("/") + "/control.jsonl") if line.strip()]
    published = [(e["monotonic_s"], np.array(e["frame_xyz"])) for e in events if e.get("event") == "published"]
    monitor = [(e["monotonic_s"], np.array(e["samples"]["fk"]["value"])) for e in events
               if e.get("event") == "monitor" and e["samples"].get("fk")]
    steps = [(e["monotonic_s"], e["phase"]) for e in events if e.get("event") == "step"]
    if not steps or len(monitor) < 5:
        continue
    times = np.array([t for t, _ in monitor])
    fk = np.array([x for _, x in monitor])
    by_phase = {}
    for t, target in published:
        if t < steps[0][0]:
            continue
        j = np.searchsorted(times, t + 0.5)
        if j >= len(times):
            break
        phase = [p for s, p in steps if s <= t][-1]
        by_phase.setdefault(phase, []).append(fk[j] - target)
    end = [e for e in events if e.get("event") == "finished"]
    print(run.rstrip("/").split("/")[-1], end[-1]["reason"] if end else "")
    for phase, d in by_phase.items():
        d = np.array(d) * 1000
        print(f"   {phase:14s} n={len(d):3d} dx {d[:, 0].mean():+5.1f} dy {d[:, 1].mean():+5.1f} "
              f"dz {d[:, 2].mean():+5.1f} mm  |dxy| 중앙값 {np.median(np.hypot(d[:, 0], d[:, 1])):4.1f} mm")

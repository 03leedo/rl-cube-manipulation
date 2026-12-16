"""12/16 실물 정책 실행 기록의 단계 진행과 종료 사유 요약 (#70).

프로젝트 루트에서: python3 records/real_run_summary.py [records/policy_real_20261216_*]
"""
import collections
import glob
import json
import sys

runs = sys.argv[1:] or sorted(glob.glob("records/policy_real_20261216_*/"))
for run in runs:
    events = [json.loads(line) for line in open(run.rstrip("/") + "/control.jsonl") if line.strip()]
    phases = []
    for e in events:
        if e.get("event") == "step" and (not phases or phases[-1] != e["phase"]):
            phases.append(e["phase"])
    end = [e for e in events if e.get("event") == "finished"]
    print(run.rstrip("/").split("/")[-1], "→".join(p[:5] for p in phases) or "-",
          end[-1]["reason"] if end else "(no finish)")

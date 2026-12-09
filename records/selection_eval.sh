# usage (저장소 루트에서): bash records/selection_eval.sh run1 run2 ...
# 각 run의 final·best 정책을 seed 0~9, 경계 8개, 개발 seed 100~129로 평가한다 (8개 병렬).
jobs=()
for r in "$@"; do for k in final best; do
  jobs+=("--run $r --policy $k --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/eval_${r}_$k")
  jobs+=("--run $r --policy $k --edge-cases --output runs/eval_${r}_${k}_edge")
  jobs+=("--run $r --policy $k --seeds $(seq -s ' ' 100 129) --output runs/eval_${r}_${k}_dev")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 8 -I{} sh -c 'python3 -m learning.evaluate --mode evaluate {} > /dev/null 2>&1'
python3 - "$@" <<'PY'
import json, sys, collections, csv
print(f"{'run':24s} {'kind':5s} {'s0-9':>5s} {'edge':>5s} {'dev30':>6s} {'act_chg':>8s}  fail reasons")
for r in sys.argv[1:]:
    for k in ("final", "best"):
        row = []; reasons = collections.Counter(); ac = None
        for suf in ("", "_edge", "_dev"):
            d = f"runs/eval_{r}_{k}{suf}"
            try:
                s = json.load(open(f"{d}/summary.json"))
            except Exception:
                row.append("ERR"); continue
            row.append(f"{s['successes']}/{s['trials']}")
            if suf == "_dev": ac = s.get("mean_action_change")
            with open(f"{d}/trials.csv") as f:
                for t in csv.DictReader(f):
                    if t["success"] not in ("1", "True"):
                        reasons[t["termination_reason"]] += 1
        print(f"{r:24s} {k:5s} {row[0]:>5s} {row[1]:>5s} {row[2]:>6s} {ac if ac is None else round(ac,3)!s:>8s}  {dict(reasons)}")
PY

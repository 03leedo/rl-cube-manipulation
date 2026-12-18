#!/usr/bin/env bash
# 학습 중 선택 평가(100회) 곡선과 최고점. 사용: scripts/full_curves.sh 이름접두사
for d in runs/${1}*/; do r=$(basename "$d"); [ -f "$d/selection_log.csv" ] || continue
  b=$(tail -n +2 "$d/selection_log.csv" | sort -t, -k3 -n | tail -1 | cut -d, -f1,3)
  echo "$r $(tail -n 4 "$d/selection_log.csv" | cut -d, -f1,3 | tr '\n' ' ') best=$b"
done

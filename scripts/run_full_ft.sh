#!/usr/bin/env bash
# full 정책 이어 학습 여러 개를 백그라운드로 띄운다. 사용: scripts/run_full_ft.sh 설정.yaml 이름접두사 seed시작 개수 [초기정책]
# 예: scripts/run_full_ft.sh configs/full_ft/j_jitter4.yaml pc2_j4 101 8
set -euo pipefail
cfg=$1; prefix=$2; seed0=$3; n=$4; init=${5:-policies/full_n2/policy.zip}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1
mkdir -p runs
for i in $(seq 0 $((n - 1))); do
  name=${prefix}_$((seed0 + i))
  nohup python3 -m learning.train --config "$cfg" --variant smooth --run-name "$name" --steps 1000000 \
    --seed $((seed0 + i)) --threads 1 --init-policy "$init" > "runs/$name.log" 2>&1 &
  echo "started $name"
done

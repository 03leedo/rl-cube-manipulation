#!/usr/bin/env bash
# Run from any directory after activating the lab PC virtual environment.
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=${PYTHON:-python3}
teacher=policies/descend_ftpc_n_s12/policy.zip
mode=${1:-help}
if (( $# )); then shift; fi
case "$mode" in
  check)
    "$py" -c 'import sys, mujoco, numpy, torch, stable_baselines3 as sb3
print(sys.executable, "MuJoCo", mujoco.__version__, "Torch", torch.__version__, "SB3", sb3.__version__)'
    "$py" -m pytest -q tests/test_single*.py tests/test_lab_five.py tests/test_five*.py \
        tests/test_field_candidate.py tests/test_p5_field_report.py
    ;;
  smoke)
    out=${1:-runs/smoke_$(date +%Y%m%d_%H%M%S)}
    "$py" -m learning.single train --out "$out" --demos 2 --teacher "$teacher" \
       --steps 48 --epochs 2 --save-every 0 --anchor-steps 16
    "$py" -m learning.single eval --model "$out/policy.zip" --out "$out/eval" --seeds 803
    echo "Smoke test only. Do not use these weights on the robot."
    ;;
  train-a|train-b)
    out=${1:?Provide a new output directory, e.g. runs/single_a}
    shift
    options=()
    if [[ $mode == train-b ]]; then
      options=(--teacher "$teacher" --demos 32 --epochs 80 --lr 0.0001 --anchor-steps 10000)
    fi
    "$py" -m learning.single train --out "$out" "${options[@]}" "$@"
    ;;
  eval|video)
    model=${1:?Provide the trained 5D policy.zip}
    out=${2:?Provide a new output directory for evaluation}
    shift 2
    flags=()
    if [[ $mode == video ]]; then flags=(--video); fi
    "$py" -m learning.single eval --model "$model" --out "$out" "${flags[@]}" "$@"
    ;;
  preflight|preview)
    model=${1:?Provide the trained 5D policy.zip}
    pose=${2:?Provide a measured, aligned ready pose YAML}
    flag=--check-start
    if [[ $mode == preview ]]; then flag=--dry-run; fi
    "$py" -m robot.control --mode policy --single-policy --config config.yaml \
        --model "$model" --ready-pose "$pose" "$flag"
    ;;
  *)
    cat <<'HELP'
Run after activating the PC Python environment. See SINGLE_POLICY.md.
  bash single_lab.sh check
  bash single_lab.sh smoke
  bash single_lab.sh train-a runs/a --steps 100000 --curriculum-steps 30000
  bash single_lab.sh train-b runs/b --steps 100000
  bash single_lab.sh eval runs/b/policy.zip runs/eval_b
  bash single_lab.sh video runs/b/policy.zip runs/video_b
  bash single_lab.sh preflight runs/b/policy.zip records/single_ready.yaml
  bash single_lab.sh preview runs/b/policy.zip records/single_ready.yaml
No command in this helper publishes motor targets.
HELP
    if [[ $mode != help ]]; then exit 2; fi
    ;;
esac

#!/usr/bin/env bash
cd ~/arm-smooth-2e45240 || exit 1
source ~/ros2_base/install/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD/vision/week07_vision_control:$PYTHONPATH
set -e
cd ~/arm50-1219
D=records/vision_first19
unset PYTHONOPTIMIZE
unset G15_PRACTICE_ZONE
M=runs/servo_c_low50_ga3b
# The runner selects ready_half by pose path. Require the same target.
POSE=runs/servo_c_low50_ga3f/join_low.yaml
cmp "$M/join_low.yaml" "$POSE" || { echo "Ready poses differ, aborting"; exit 1; }
echo "GA3B | ready midpoints ON | strict"
mode=()
case "${1:-auto}" in
  auto) ;;
  split) mode=(--split-start) ;;
  *) echo 'Use session_ga3b_mid.sh [split]' >&2; exit 2 ;;
esac
test "$#" -le 1 || exit 2
record=$(mktemp -d records/ga3b_mid_XXXXXXXX)
echo "모델 로딩 중 | $record"
exec python3 -m robot.control --mode policy --config "$M/config.yaml" --model "$M/policy_final.zip" --ready-pose "$POSE" --configured-ready --no-open-empty-gripper --prepare-first --real --standby "${mode[@]}" --record "$record"

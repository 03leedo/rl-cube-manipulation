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
export G15_PRACTICE_ZONE=two_cells
echo "연습용 two_cells | 도달 검사, 목표 영역, 준비 자세 간격 확인 | 기본 ga3f"
if [ "$#" -eq 0 ]; then set -- ga3f; fi
case "${1:-xy4}" in
  xy3|xy4|xy5|xy5r|xy5z|ga1|ga3|ga3b|ga3f) M=runs/servo_c_low50_${1:-xy4} ;;
  kwak|steady|steady4|carry) M=runs/${1}_low50 ;;
  *) echo 'Use session.sh xy5|xy5z|xy5r|ga1|ga3|ga3b|ga3f|carry|steady|steady4|kwak|xy3|xy4 [split]' >&2; exit 2 ;;
esac
mode=()
case "${2:-auto}" in
  auto) ;;
  split) mode=(--split-start) ;;
  *) echo 'Use session.sh MODEL [split]' >&2; exit 2 ;;
esac
test "$#" -le 2 || exit 2
record=$(mktemp -d records/practice_wide_XXXXXXXX)
echo "모델 로딩 중 | $record"
exec python3 -m robot.control --mode policy --config "$M/config.yaml" --model "$M/policy_final.zip" --ready-pose "$M/join_low.yaml" --configured-ready --no-open-empty-gripper --prepare-first --real --standby "${mode[@]}" --record "$record"

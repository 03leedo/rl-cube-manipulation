#!/usr/bin/env bash
# full_n2 정책 전용 실행 스크립트 (이 폴더의 빌드·설정·기록만 사용)
# 다른 폴더(세션)가 팔·카메라·노드를 쓰고 있으면 아무것도 시작하지 않는다.
#
#   scripts/full_run.sh status    누가 장비/노드를 쓰는지 표시
#   scripts/full_run.sh nodes     FK·IK·카메라·비전 시작 (팔 안 움직임)
#   scripts/full_run.sh driver    드라이버 시작 (시작 시 토크 꺼짐 → 팔을 받치고 실행)
#   scripts/full_run.sh torque    토크 켜기 (현재 자세 유지)
#   scripts/full_run.sh check     정책 사전 점검 (--check-start, 명령 안 보냄)
#   scripts/full_run.sh run       정책 실행기 대기 (--real --from-current)
#   scripts/full_run.sh go        한 회차 시작 서비스 호출 (이때부터 팔이 움직임)
#   scripts/full_run.sh stop      이 폴더에서 띄운 프로세스만 종료
set -eo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
MODEL=policies/full_n2/policy.zip
PIDS="$HERE/records/full_run.pids"
export ROS_DOMAIN_ID="${FULL_ROS_DOMAIN_ID:-15}"   # 수업 장비 공통 도메인
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
mkdir -p records

ros_env() {
  source ~/ros2_base/install/setup.bash
  source "$HERE/ros2_ws/install/setup.bash"
  source "$HERE/vision/install/setup.bash"
}

# 이 폴더가 아닌 곳에서 돌고 있는 로봇 관련 프로세스
foreign() {
  local p cwd
  for p in $(pgrep -f 'week06_ee_control|top_camera_publisher|perception\.vision|robot\.control' || true); do
    cwd=$(readlink "/proc/$p/cwd" 2>/dev/null) || continue
    [ "$cwd" = "$HERE" ] && continue
    echo "$p $cwd $(ps -o args= -p "$p" | cut -c1-80)"
  done
}

guard() {
  local f; f=$(foreign)
  if [ -n "$f" ]; then
    echo "다른 폴더에서 로봇 프로세스가 돌고 있어 시작하지 않습니다:"; echo "$f"; exit 1
  fi
}

spawn() {  # spawn 이름 명령...
  local name=$1; shift
  local log="records/${name}_$(date +%Y%m%d_%H%M%S).log"
  setsid bash -c "$*" > "$log" 2>&1 &
  echo "$! $name" >> "$PIDS"
  echo "$name 시작 (pid $!, 로그 $log)"
}

case "${1:-status}" in
  status)
    echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
    f=$(foreign); [ -n "$f" ] && { echo "[다른 폴더 프로세스]"; echo "$f"; } || echo "다른 폴더 프로세스 없음"
    [ ! -s "$PIDS" ] || { echo "[이 폴더 프로세스]"; while read -r p n; do kill -0 "$p" 2>/dev/null && echo "$p $n 실행 중" || echo "$p $n 종료됨"; done < "$PIDS"; } ;;
  nodes)
    guard
    spawn fk     "source ~/ros2_base/install/setup.bash && source $HERE/ros2_ws/install/setup.bash && ros2 run week06_ee_control fk_solver"
    spawn ik     "source ~/ros2_base/install/setup.bash && source $HERE/ros2_ws/install/setup.bash && ros2 run week06_ee_control ik_solver"
    spawn cam    "cd $HERE && source ~/ros2_base/install/setup.bash && source $HERE/vision/install/setup.bash && source ~/week7/.venv/bin/activate && python3 -m week07_vision_control.top_camera_publisher --ros-args -p config_path:=$HERE/vision/week07_vision_control/config/vision.yaml"
    spawn vision "cd $HERE && source ~/ros2_base/install/setup.bash && source $HERE/vision/install/setup.bash && source ~/week7/.venv/bin/activate && python3 -m perception.vision --config config.yaml --calibration calibration.yaml" ;;
  driver)
    pgrep -f 'week06_ee_control/arm_driver|run week06_ee_control arm_driver' >/dev/null && { echo "드라이버가 이미 떠 있어 시작하지 않습니다"; exit 1; }
    spawn driver "source ~/ros2_base/install/setup.bash && source $HERE/ros2_ws/install/setup.bash && ros2 run week06_ee_control arm_driver" ;;
  torque)
    ros_env; ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}' ;;
  check)
    ros_env; python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" --from-current --open-empty-gripper --check-start ;;
  run)
    ros_env; python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" --from-current --open-empty-gripper --async-ik --real \
      --record "records/full_n2_real_$(date +%Y%m%d_%H%M%S)" ;;
  go)
    ros_env; ros2 service call /g15/start std_srvs/srv/Trigger '{}' ;;
  stop)
    [ -s "$PIDS" ] || { echo "이 폴더에서 띄운 프로세스 없음"; exit 0; }
    while read -r p n; do kill -- -"$p" 2>/dev/null && echo "$n 종료 (pid $p)"; done < "$PIDS"
    rm -f "$PIDS" ;;
  *) sed -n 2,13p "$0"; exit 1 ;;
esac
